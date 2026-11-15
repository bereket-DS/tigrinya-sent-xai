"""
Scrape YouTube comments for every video of a channel.

Location:  <project_root>/src/data/youtube_comments.py
Output:    <project_root>/data/raw/youtube/<video_id>.csv   (one file per video)
Skips:     <project_root>/data/raw/youtube/<video_id>.skip  (videos with no usable comments)
API key:   YOUTUBE_API_KEY in <project_root>/.env

Run from anywhere:  python src/data/youtube_comments.py

Resume behaviour: videos that already have a .csv or .skip file are not
requested again. If the daily quota runs out, run the script again the next
day and it continues where it stopped.
"""

import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# ---------------------------------------------------------------- settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # src/data/ -> project root
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("YOUTUBE_API_KEY")
if not API_KEY:
    raise SystemExit("YOUTUBE_API_KEY not found. Check your .env file.")

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "youtube"
RAW_DIR.mkdir(parents=True, exist_ok=True)

MAX_COMMENTS_PER_VIDEO = 2000    # top-level comments per video
PAUSE_SECONDS = 0.3              # small pause between videos

youtube = build("youtube", "v3", developerKey=API_KEY)


# ---------------------------------------------------------------- file helpers
def video_file(video_id):
    return RAW_DIR / f"{video_id}.csv"


def skip_file(video_id):
    return RAW_DIR / f"{video_id}.skip"


def already_done(video_id):
    return video_file(video_id).exists() or skip_file(video_id).exists()


def save_video(video_id, df):
    """Atomic save: the final file is either complete or does not exist."""
    final = video_file(video_id)
    tmp = final.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, final)


def mark_skipped(video_id, reason):
    skip_file(video_id).write_text(reason, encoding="utf-8")


# ---------------------------------------------------------------- channel lookup
def resolve_channel(query):
    """Accepts @handle, channel URL, channel ID (UC...), or a plain name.
    Returns (channel_title, channel_id, uploads_playlist_id)."""
    q = query.strip()
    handle = channel_id = None

    if q.startswith("http"):
        path = urlparse(q).path
        m = re.match(r"^/(@[\w.\-]+)", path)
        if m:
            handle = m.group(1)
        m = re.match(r"^/channel/(UC[\w-]{22})", path)
        if m:
            channel_id = m.group(1)
        if not (handle or channel_id):            # /c/Name or /user/Name
            q = path.strip("/").split("/")[-1]
    elif q.startswith("@"):
        handle = q
    elif re.fullmatch(r"UC[\w-]{22}", q):
        channel_id = q

    if handle:
        resp = youtube.channels().list(
            part="snippet,contentDetails", forHandle=handle).execute()
    elif channel_id:
        resp = youtube.channels().list(
            part="snippet,contentDetails", id=channel_id).execute()
    else:
        # plain name: search (100 quota units) and let the user choose
        res = youtube.search().list(
            part="snippet", q=q, type="channel", maxResults=5).execute()
        if not res["items"]:
            raise ValueError("No channel found")
        for i, it in enumerate(res["items"], 1):
            print(f"{i}. {it['snippet']['channelTitle']}  ({it['snippet']['channelId']})")
        choice = int(input("Choose a channel number: ")) - 1
        cid = res["items"][choice]["snippet"]["channelId"]
        resp = youtube.channels().list(
            part="snippet,contentDetails", id=cid).execute()

    if not resp.get("items"):
        raise ValueError("Channel not found")
    ch = resp["items"][0]
    uploads = ch.get("contentDetails", {}).get("relatedPlaylists", {}).get("uploads")
    return ch["snippet"]["title"], ch["id"], uploads


# ---------------------------------------------------------------- video listing
def list_channel_videos(uploads_playlist_id, max_videos=None):
    """Cheap listing (about 1 quota unit per 50 videos) via the uploads playlist."""
    ids, token = [], None
    while True:
        resp = youtube.playlistItems().list(
            part="contentDetails", playlistId=uploads_playlist_id,
            maxResults=50, pageToken=token,
        ).execute()
        ids += [it["contentDetails"]["videoId"] for it in resp["items"]]
        token = resp.get("nextPageToken")
        if not token or (max_videos and len(ids) >= max_videos):
            break
    return ids[:max_videos] if max_videos else ids


def list_videos_via_search(channel_id, max_videos=None):
    """Fallback (100 quota units per 50 videos) if the uploads playlist is unavailable."""
    ids, token = [], None
    while True:
        resp = youtube.search().list(
            part="id", channelId=channel_id, type="video",
            order="date", maxResults=50, pageToken=token,
        ).execute()
        ids += [it["id"]["videoId"] for it in resp["items"]]
        token = resp.get("nextPageToken")
        if not token or (max_videos and len(ids) >= max_videos):
            break
    return ids[:max_videos] if max_videos else ids


def get_video_ids(channel_id, uploads, max_videos):
    if uploads:
        try:
            return list_channel_videos(uploads, max_videos)
        except HttpError as e:
            if "playlistNotFound" not in str(e):
                raise
    print("Uploads playlist not available, falling back to search...")
    return list_videos_via_search(channel_id, max_videos)


# ---------------------------------------------------------------- comments
def get_video_info(video_id):
    resp = youtube.videos().list(part="snippet", id=video_id).execute()
    if not resp["items"]:
        raise ValueError("Video not found (private or deleted)")
    sn = resp["items"][0]["snippet"]
    return {
        "video_title": sn["title"],
        "channel": sn["channelTitle"],
        "video_url": f"https://www.youtube.com/watch?v={video_id}",
    }


def get_comments(video_id, max_comments=MAX_COMMENTS_PER_VIDEO):
    info = get_video_info(video_id)
    comments, token = [], None
    while len(comments) < max_comments:
        resp = youtube.commentThreads().list(
            part="snippet", videoId=video_id, maxResults=100,
            pageToken=token, textFormat="plainText",
        ).execute()
        for item in resp["items"]:
            s = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                **info,
                "author": s["authorDisplayName"],
                "text": s["textDisplay"],
                "likes": s["likeCount"],
                "published": s["publishedAt"],
            })
        token = resp.get("nextPageToken")
        if not token:
            break
    return pd.DataFrame(comments[:max_comments])


# ---------------------------------------------------------------- main
def main():
    query = input("Channel (@handle, URL, ID or name): ")
    title, channel_id, uploads = resolve_channel(query)
    print(f"Channel: {title}")

    limit = input("How many latest videos? (Enter = all): ").strip()
    max_videos = int(limit) if limit else None

    video_ids = get_video_ids(channel_id, uploads, max_videos)
    if not video_ids:
        raise SystemExit("This channel has no public videos to scrape.")
    print(f"Found {len(video_ids)} videos")

    total = len(video_ids)
    new_comments = 0

    for n, vid in enumerate(video_ids, 1):
        tag = f"[{n}/{total}]"

        if already_done(vid):
            print(f"{tag} already processed, skipping")
            continue

        try:
            df = get_comments(vid)
        except HttpError as e:
            msg = str(e)
            if "commentsDisabled" in msg:
                mark_skipped(vid, "comments disabled")
                print(f"{tag} comments disabled, skipping")
                continue
            if "quotaExceeded" in msg:
                print("Daily quota reached. Run again tomorrow, it will resume.")
                break
            print(f"{tag} error (will retry next run): {e}")
            continue
        except ValueError as e:                  # private or deleted video
            mark_skipped(vid, str(e))
            print(f"{tag} {e}, skipping")
            continue

        if df.empty:
            mark_skipped(vid, "no comments")
            print(f"{tag} no comments")
            continue

        save_video(vid, df)
        new_comments += len(df)
        print(f"{tag} +{len(df)} comments")
        time.sleep(PAUSE_SECONDS)

    print(f"Done. {new_comments} new comments saved in {RAW_DIR}")


if __name__ == "__main__":
    main()
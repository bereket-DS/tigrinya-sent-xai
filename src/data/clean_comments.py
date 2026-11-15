"""
Clean scraped YouTube comments incrementally: keep Tigrinya (Ge'ez script), keep emojis.
Cleaned comments are saved PER CHANNEL, so no single file gets too large to open.

Location: <project_root>/src/data/clean_comments.py
Input:    <project_root>/data/raw/youtube/*.csv
Output:   <project_root>/data/processed/channels/<channel>_part001.csv, _part002.csv, ...
          (one set of files per channel, at most MAX_ROWS_PER_FILE rows each)
          <project_root>/data/processed/youtube_comments_rejected.csv
Tracker:  <project_root>/data/processed/processed_videos.txt

Columns added to every cleaned row:
    text_clean : cleaned text (emojis kept or converted to words, see EMOJI_MODE)
    text_geez  : ONLY Ge'ez script + real emoji characters (Latin letters, digits etc. removed)
    label      : empty - fill in by hand: positive / negative

Only raw files that are not yet listed in the tracker are processed, and their
results are appended to the existing channel files (your labels are never touched).

Usage:
    python src/data/clean_comments.py            # process only new videos
    python src/data/clean_comments.py --rebuild  # reprocess everything (after changing settings)
                                                 # labels are carried over for unchanged text_clean
    python src/data/clean_comments.py --resplit  # re-cut existing channel files into parts
                                                 # (no reprocessing, labels untouched)

pip install pandas emoji
"""

import argparse
import html
import os
import re
from pathlib import Path

import emoji
import pandas as pd

# ---------------------------------------------------------------- settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "youtube"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
CHANNEL_DIR = OUT_DIR / "channels"
REJECTED = OUT_DIR / "youtube_comments_rejected.csv"
TRACKER = OUT_DIR / "processed_videos.txt"

CHANNEL_COLUMN = "channel"          # column in the raw CSVs holding the channel name
UNKNOWN_CHANNEL = "unknown_channel"  # used if that column is missing or empty
MAX_ROWS_PER_FILE = 20000            # a channel is split into parts of at most this many rows

MIN_GEEZ_LETTERS = 2      # at least this many Ge'ez letters in a comment
MIN_GEEZ_RATIO = 0.6      # share of letters that must be Ge'ez
KEEP_EMOJI_ONLY = False   # keep comments that contain only emojis?
EMOJI_MODE = "text"       # "keep" = leave emojis as they are in text_clean
                          # "text" = convert to words, e.g. " emoji_red_heart "
                          # (text_geez always keeps real emoji characters)

# ---------------------------------------------------------------- patterns
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@[\w.\-]+")
TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
ZERO_WIDTH = re.compile(r"[\u200b\u200c\u200e\u200f\ufeff]")   # keeps \u200d (emoji joiner)
REPEATS = re.compile(r"(.)\1{3,}")                             # 4+ same chars -> 3
GEEZ_LETTER = re.compile(r"[\u1200-\u135F\u1380-\u138F\u2D80-\u2DDF\uAB00-\uAB2F]")
# any Ge'ez character, including Ge'ez punctuation/digits (\u1360-\u137F)
GEEZ_ANY = re.compile(r"[\u1200-\u139F\u2D80-\u2DDF\uAB00-\uAB2F]")
KEEP_PUNCT = set(".,!?")

REJECTED_KEY = ["video_url", "author", "text", "published"]


# ---------------------------------------------------------------- text processing
def clean_text(t):
    t = html.unescape(str(t))
    t = URL.sub(" ", t)
    t = MENTION.sub(" ", t)
    t = TIMESTAMP.sub(" ", t)
    t = ZERO_WIDTH.sub("", t)
    t = REPEATS.sub(r"\1\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


def classify(t):
    """Decide whether a cleaned comment is Tigrinya text."""
    letters = [c for c in t if c.isalpha()]     # emojis, digits, punctuation are not letters
    if not letters:
        return "emoji_only" if emoji.emoji_count(t) else "empty"
    geez = sum(1 for c in letters if GEEZ_LETTER.match(c))
    if geez < MIN_GEEZ_LETTERS:
        return "not_tigrinya_script"
    if geez / len(letters) < MIN_GEEZ_RATIO:
        return "mostly_other_script"
    return "ok"


def geez_with_emoji(t):
    """Keep only Ge'ez characters, real emojis, spaces and basic punctuation."""
    emoji_end = {e["match_start"]: e["match_end"] for e in emoji.emoji_list(t)}
    out, i = [], 0
    while i < len(t):
        if i in emoji_end:                       # whole emoji (handles joined/multi-char emojis)
            out.append(t[i:emoji_end[i]])
            i = emoji_end[i]
            continue
        c = t[i]
        if GEEZ_ANY.match(c) or c.isspace() or c in KEEP_PUNCT:
            out.append(c)
        i += 1
    return re.sub(r"\s+", " ", "".join(out)).strip()


def emojis_to_text(t):
    t = emoji.demojize(t, delimiters=(" emoji_", " "))
    return re.sub(r"\s+", " ", t).strip()


# ---------------------------------------------------------------- file helpers
def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


def write_csv_atomic(df, path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def read_tracker():
    if not TRACKER.exists():
        return set()
    return set(TRACKER.read_text(encoding="utf-8").split())


def write_tracker(ids):
    tmp = TRACKER.with_suffix(".txt.tmp")
    tmp.write_text("\n".join(sorted(ids)), encoding="utf-8")
    os.replace(tmp, TRACKER)


def channel_slug(name):
    slug = re.sub(r"[^\w\-]+", "_", str(name), flags=re.UNICODE).strip("_")[:80]
    return slug or UNKNOWN_CHANNEL


def part_path(slug, n):
    return CHANNEL_DIR / f"{slug}_part{n:03d}.csv"


def list_parts(slug):
    return sorted(CHANNEL_DIR.glob(f"{slug}_part*.csv"))


def existing_texts(slug):
    """All text_clean values already stored for a channel (across all its parts)."""
    seen = set()
    for p in list_parts(slug):
        d = read_csv(p)
        if "text_clean" in d:
            seen.update(d["text_clean"])
    return seen


def append_rows(slug, rows):
    """Append rows to a channel: fill the last part up to the limit, then start new parts.
    Parts that are already full are never rewritten."""
    parts = list_parts(slug)
    n = len(parts)
    if parts:
        last = read_csv(parts[-1])
        room = MAX_ROWS_PER_FILE - len(last)
        if room > 0:
            write_csv_atomic(pd.concat([last, rows.iloc[:room]], ignore_index=True), parts[-1])
            rows = rows.iloc[room:]
    while len(rows):
        n += 1
        write_csv_atomic(rows.iloc[:MAX_ROWS_PER_FILE], part_path(slug, n))
        rows = rows.iloc[MAX_ROWS_PER_FILE:]
    return n


def resplit():
    """Re-cut all existing channel files into parts of MAX_ROWS_PER_FILE rows."""
    files = sorted(CHANNEL_DIR.glob("*.csv"))
    if not files:
        print("No channel files found. Nothing to do.")
        return
    df = pd.concat((read_csv(f) for f in files), ignore_index=True)
    df[CHANNEL_COLUMN] = df[CHANNEL_COLUMN].fillna("").astype(str).str.strip()
    df.loc[df[CHANNEL_COLUMN] == "", CHANNEL_COLUMN] = UNKNOWN_CHANNEL
    written = set()
    for channel, g in df.groupby(CHANNEL_COLUMN, sort=True):
        slug = channel_slug(channel)
        g = g.reset_index(drop=True)
        for i in range(0, len(g), MAX_ROWS_PER_FILE):
            p = part_path(slug, i // MAX_ROWS_PER_FILE + 1)
            write_csv_atomic(g.iloc[i:i + MAX_ROWS_PER_FILE], p)
            written.add(p)
        print(f"  {slug}: {len(g)} rows")
    for f in files:                      # remove old files only after all new ones are written
        if f not in written:
            f.unlink()
    print(f"Done: {len(written)} part file(s) in {CHANNEL_DIR}")


def load_existing_labels():
    """Collect manual labels from existing channel files: {text_clean: label}."""
    labels = {}
    for p in CHANNEL_DIR.glob("*.csv"):
        d = read_csv(p)
        if {"text_clean", "label"} <= set(d.columns):
            d["label"] = d["label"].fillna("")
            labels.update({t: l for t, l in zip(d["text_clean"], d["label"]) if l})
    return labels


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true",
                        help="ignore previous results and reprocess every raw file")
    parser.add_argument("--resplit", action="store_true",
                        help="re-cut existing channel files into parts, no reprocessing")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CHANNEL_DIR.mkdir(parents=True, exist_ok=True)

    if args.resplit:
        resplit()
        return

    all_files = sorted(RAW_DIR.glob("*.csv"))
    if not all_files:
        raise SystemExit(f"No CSV files found in {RAW_DIR}. Run youtube_comments.py first.")

    if args.rebuild:
        done = set()
        old_rejected = pd.DataFrame()
        saved_labels = load_existing_labels()      # keep your manual labels
        print("Rebuild: reprocessing all videos.")
    else:
        done = read_tracker()
        old_rejected = read_csv(REJECTED)
        saved_labels = {}

    new_files = [f for f in all_files if f.stem not in done]
    if not new_files:
        print("No new videos to process. Nothing to do.")
        return
    print(f"{len(new_files)} new video(s) to process "
          f"({len(done)} already done).")

    df = pd.concat(
        (pd.read_csv(f, encoding="utf-8-sig") for f in new_files),
        ignore_index=True,
    )
    df["text"] = df["text"].fillna("")
    if CHANNEL_COLUMN not in df.columns:
        df[CHANNEL_COLUMN] = UNKNOWN_CHANNEL
    df[CHANNEL_COLUMN] = df[CHANNEL_COLUMN].fillna("").astype(str).str.strip()
    df.loc[df[CHANNEL_COLUMN] == "", CHANNEL_COLUMN] = UNKNOWN_CHANNEL
    n_raw = len(df)

    # 1. clean the text
    df["text_clean"] = df["text"].map(clean_text)

    # 2. decide: is it Tigrinya?
    df["status"] = df["text_clean"].map(classify)
    keep = df["status"].eq("ok")
    if KEEP_EMOJI_ONLY:
        keep |= df["status"].eq("emoji_only")
    kept, rejected = df[keep].copy(), df[~keep].copy()

    # 3. Ge'ez-only column (real emojis kept), then emoji handling for text_clean
    kept["text_geez"] = kept["text_clean"].map(geez_with_emoji)
    if EMOJI_MODE == "text":
        kept["text_clean"] = kept["text_clean"].map(emojis_to_text)

    # 4. empty label column for manual judgment (positive / negative)
    kept["label"] = kept["text_clean"].map(saved_labels).fillna("")

    # 5. remove duplicates inside the new batch (per channel)
    before = len(kept)
    kept = kept.drop(columns="status").drop_duplicates(subset=[CHANNEL_COLUMN, "text_clean"])

    # 6. append to each channel's own file (existing rows and labels stay untouched)
    if args.rebuild:
        for p in CHANNEL_DIR.glob("*.csv"):
            p.unlink()

    added, totals = 0, {}
    for channel, group in kept.groupby(CHANNEL_COLUMN, sort=True):
        slug = channel_slug(channel)
        group = group[~group["text_clean"].isin(existing_texts(slug))]
        if group.empty:
            continue
        totals[slug] = append_rows(slug, group)
        added += len(group)
    dupes = before - added

    # 7. rejected stays in one file; tracker is written last
    new_rejected = pd.concat([old_rejected, rejected], ignore_index=True)
    new_rejected = new_rejected.drop_duplicates(subset=REJECTED_KEY)
    write_csv_atomic(new_rejected, REJECTED)
    write_tracker(done | {f.stem for f in new_files})

    print(f"New raw comments:   {n_raw}")
    print(f"Added to clean:     {added}  ({dupes} duplicates removed)")
    print(f"Added to rejected:  {len(rejected)}")
    print(rejected["status"].value_counts().to_string())
    print("Channel files updated:")
    for name, n in totals.items():
        print(f"  {name}: {n} part file(s) in total")
    print(f"Rejected total: {len(new_rejected)}")


if __name__ == "__main__":
    main()
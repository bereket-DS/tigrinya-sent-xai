"""
Draw a random sample of cleaned comments per channel for manual sentiment labeling,
and merge the finished labels back into the channel files.

Location: <project_root>/src/data/sample_for_labeling.py
Input:    <project_root>/data/processed/channels/*.csv      (from clean_comments.py)
Output:   <project_root>/data/processed/labeling/labeling_sample.csv

Workflow:
    1. python src/data/sample_for_labeling.py --per-channel 1000
       -> appends up to 1000 NEW random comments per channel to labeling_sample.csv
          (comments that were already sampled or already labeled are never drawn again,
           so running it again gives you a fresh batch)
    2. Open labeling_sample.csv and fill the `label` column: positive or negative
       (rows you cannot judge: leave the label empty or write skip)
    3. python src/data/sample_for_labeling.py --merge
       -> copies the labels back into the channel files (the `label` column there)

pip install pandas
"""

import argparse
import os
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHANNEL_DIR = PROJECT_ROOT / "data" / "processed" / "channels"
LABEL_DIR = PROJECT_ROOT / "data" / "processed" / "labeling"
SAMPLE = LABEL_DIR / "labeling_sample.csv"

CHANNEL_COLUMN = "channel"
VALID_LABELS = {"positive", "negative"}
SAMPLE_COLUMNS = ["channel", "text_geez", "label", "text_clean", "video_url"]


# ---------------------------------------------------------------- helpers
def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig") if path.exists() else pd.DataFrame()


def write_csv_atomic(df, path):
    tmp = path.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, path)


def channel_files():
    files = sorted(CHANNEL_DIR.glob("*.csv"))
    if not files:
        raise SystemExit(f"No channel files in {CHANNEL_DIR}. Run clean_comments.py first.")
    return files


def clean_label(x):
    return "" if pd.isna(x) else str(x).strip().lower()


# ---------------------------------------------------------------- sampling
def make_sample(per_channel, seed):
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    old = read_csv(SAMPLE)
    taken = set()
    if not old.empty:
        taken = set(zip(old[CHANNEL_COLUMN], old["text_clean"]))

    df = pd.concat((read_csv(f) for f in channel_files()), ignore_index=True)
    if "label" not in df:
        df["label"] = ""
    df["label"] = df["label"].map(clean_label)
    for col in SAMPLE_COLUMNS:
        if col not in df:
            df[col] = ""

    # candidates: not labeled yet and not already in the sample file
    key = list(zip(df[CHANNEL_COLUMN], df["text_clean"]))
    free = df[(df["label"] == "") & pd.Series([k not in taken for k in key], index=df.index)]

    parts = []
    for channel, g in free.groupby(CHANNEL_COLUMN, sort=True):
        n = min(per_channel, len(g))
        parts.append(g.sample(n=n, random_state=seed))
        print(f"  {channel}: {n} sampled ({len(g)} unlabeled available)")
    if not parts:
        print("Nothing left to sample.")
        return

    new = pd.concat(parts, ignore_index=True)[SAMPLE_COLUMNS]
    new["label"] = ""
    new = new.sample(frac=1, random_state=seed).reset_index(drop=True)   # mix channels
    out = pd.concat([old, new], ignore_index=True) if not old.empty else new
    write_csv_atomic(out, SAMPLE)
    print(f"Added {len(new)} rows -> {SAMPLE}  (total {len(out)})")


# ---------------------------------------------------------------- merge back
def merge_labels():
    sample = read_csv(SAMPLE)
    if sample.empty:
        raise SystemExit(f"{SAMPLE} not found or empty.")
    sample["label"] = sample["label"].map(clean_label)

    bad = sample[(sample["label"] != "") & ~sample["label"].isin(VALID_LABELS | {"skip"})]
    if len(bad):
        print(f"WARNING: {len(bad)} rows have an unrecognised label and were ignored. Examples:")
        print(bad["label"].value_counts().head(10).to_string())
    good = sample[sample["label"].isin(VALID_LABELS)]
    mapping = {(c, t): l for c, t, l in
               zip(good[CHANNEL_COLUMN], good["text_clean"], good["label"])}

    changed_total = 0
    for f in channel_files():
        d = read_csv(f)
        if d.empty:
            continue
        old = d["label"].map(clean_label) if "label" in d else pd.Series("", index=d.index)
        new = pd.Series([mapping.get((c, t), o) for c, t, o in
                         zip(d[CHANNEL_COLUMN], d["text_clean"], old)], index=d.index)
        n = int((new != old).sum())
        if n:
            d["label"] = new
            write_csv_atomic(d, f)
            changed_total += n
            print(f"  {f.name}: {n} labels written")

    print(f"Merged {changed_total} labels into channel files.")
    print("Labeled in sample file:")
    print(good["label"].value_counts().to_string() if len(good) else "  (none yet)")


# ---------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-channel", type=int, default=1000,
                        help="how many new comments to draw per channel (default 1000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--merge", action="store_true",
                        help="copy labels from labeling_sample.csv into the channel files")
    args = parser.parse_args()

    if args.merge:
        merge_labels()
    else:
        make_sample(args.per_channel, args.seed)


if __name__ == "__main__":
    main()
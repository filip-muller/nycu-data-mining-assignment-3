"""
Exploratory Data Analysis for the HAR accelerometer dataset.

Goal: understand the raw data so we can design features and a model in a
structured way. Outputs printed summaries (and can be extended to save figures).

Run from repo root:  python3 scripts/eda.py
"""

import glob
import os
import random
from collections import Counter

import numpy as np
import pandas as pd

TRAIN_GLOB = "data/train/train/User_*/*.csv"
TEST_GLOB = "data/test/test/User_*/*.csv"
FEATURE_COLS = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z"]


def label_distribution(files):
    """One label per file -> overall class balance."""
    labels = []
    for f in files:
        df = pd.read_csv(f, usecols=["label"], nrows=1)
        labels.append(int(df["label"].iloc[0]))
    return Counter(labels)


def sequence_stats(files, sample_n=500, seed=0):
    """Sequence-length distribution + sanity checks on a sample."""
    random.seed(seed)
    samp = files if len(files) <= sample_n else random.sample(files, sample_n)
    lens = []
    multi_label = 0
    for f in samp:
        df = pd.read_csv(f)
        lens.append(len(df))
        if df["label"].nunique() != 1:
            multi_label += 1
    return lens, multi_label, len(samp)


def feature_ranges(files, sample_n=300, seed=0):
    """Per-feature min/mean/max across a sample of files (row-level)."""
    random.seed(seed)
    samp = files if len(files) <= sample_n else random.sample(files, sample_n)
    chunks = [pd.read_csv(f, usecols=FEATURE_COLS) for f in samp]
    big = pd.concat(chunks, ignore_index=True)
    return big.describe()


def per_user_label_counts(files):
    """How many files / which labels each user has (train only)."""
    rows = []
    for f in files:
        user = os.path.basename(os.path.dirname(f))
        df = pd.read_csv(f, usecols=["label"], nrows=1)
        rows.append((user, int(df["label"].iloc[0])))
    df = pd.DataFrame(rows, columns=["user", "label"])
    return df


def main():
    train_files = sorted(glob.glob(TRAIN_GLOB))
    test_files = sorted(glob.glob(TEST_GLOB))
    print(f"train files: {len(train_files)}  test files: {len(test_files)}")

    print("\n=== label distribution (full train) ===")
    dist = label_distribution(train_files)
    total = sum(dist.values())
    for k in sorted(dist):
        print(f"  label {k}: {dist[k]:5d}  ({100*dist[k]/total:5.1f}%)")

    print("\n=== sequence length (sample) ===")
    lens, multi, n = sequence_stats(train_files)
    print(f"  sampled {n} files; min={min(lens)} max={max(lens)} mean={np.mean(lens):.1f}")
    print(f"  length counts: {Counter(lens).most_common(5)}")
    print(f"  files with >1 distinct label: {multi}")

    print("\n=== feature ranges (sample, row-level) ===")
    print(feature_ranges(train_files))

    print("\n=== per-user summary (train) ===")
    pu = per_user_label_counts(train_files)
    files_per_user = pu.groupby("user").size()
    labels_per_user = pu.groupby("user")["label"].nunique()
    print(f"  files/user: min={files_per_user.min()} max={files_per_user.max()} mean={files_per_user.mean():.1f}")
    print(f"  distinct labels/user: min={labels_per_user.min()} max={labels_per_user.max()} mean={labels_per_user.mean():.1f}")
    print("  label counts cross-tab (users x label, head):")
    print(pd.crosstab(pu["user"], pu["label"]).head())


if __name__ == "__main__":
    main()

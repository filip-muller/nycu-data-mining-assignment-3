"""
Investigation: is there exploitable TEMPORAL/ORDERING structure across files?

Each file is a "5-minute window". file_id is a global sequential ID. If, within
a user, consecutive file_ids are chronologically adjacent recordings, then
neighboring files might share the same activity label -> we could add
"neighbor context" features. The competition says windows are independent, so
this checks whether that's actually true.

We measure:
  1. Per-user, sorting files by file_id: how often do ADJACENT files share a
     label, vs the chance level expected if labels were shuffled within the user?
  2. Are file_ids contiguous within a user (gap structure), and do users
     interleave in file_id space or occupy contiguous blocks?
  3. Same contiguity check for the TEST set (no labels, but tells us whether
     neighbor info could even exist there).

Run:  python3 scripts/investigate_ordering.py
"""

import glob
import os
from collections import defaultdict

import numpy as np
import pandas as pd


def load_labels_by_user(split):
    pattern = f"data/{split}/{split}/User_*/*.csv"
    files = sorted(glob.glob(pattern))
    by_user = defaultdict(list)  # user -> list of (file_id, label)
    for f in files:
        user = os.path.basename(os.path.dirname(f))
        df = pd.read_csv(f, usecols=lambda c: c in ("label", "file_id"), nrows=1) \
            if split == "train" else pd.read_csv(f, usecols=["file_id"], nrows=1)
        fid = int(df["file_id"].iloc[0])
        lab = int(df["label"].iloc[0]) if "label" in df.columns else -1
        by_user[user].append((fid, lab))
    for u in by_user:
        by_user[u].sort()
    return by_user


def adjacency_analysis(by_user):
    adj_same = 0
    adj_total = 0
    chance_sum = 0.0
    chance_n = 0
    for u, seq in by_user.items():
        labs = [l for _, l in seq]
        for i in range(1, len(labs)):
            adj_total += 1
            if labs[i] == labs[i - 1]:
                adj_same += 1
        # chance level: P(two random files same label) = sum p_c^2
        vals, counts = np.unique(labs, return_counts=True)
        p = counts / counts.sum()
        chance_sum += np.sum(p ** 2)
        chance_n += 1
    return adj_same / adj_total, chance_sum / chance_n


def contiguity_analysis(by_user):
    """Within a user: fraction of consecutive file_ids that differ by exactly 1.
    Also whether users occupy contiguous blocks (max overlap across users)."""
    diff1 = 0
    diff_total = 0
    ranges = []
    for u, seq in by_user.items():
        fids = [f for f, _ in seq]
        for i in range(1, len(fids)):
            diff_total += 1
            if fids[i] - fids[i - 1] == 1:
                diff1 += 1
        ranges.append((min(fids), max(fids), len(fids), u))
    ranges.sort()
    # detect interleaving: does any user's [min,max] overlap the next user's?
    overlaps = 0
    for i in range(1, len(ranges)):
        if ranges[i][0] <= ranges[i - 1][1]:
            overlaps += 1
    return diff1 / diff_total, overlaps, len(ranges), ranges


def main():
    print("=== TRAIN: adjacency (do neighboring files share a label?) ===")
    tr = load_labels_by_user("train")
    same_rate, chance = adjacency_analysis(tr)
    print(f"  adjacent-same-label rate: {same_rate:.4f}")
    print(f"  chance level (shuffled):  {chance:.4f}")
    print(f"  lift over chance:         {same_rate - chance:+.4f}  "
          f"({'EXPLOITABLE' if same_rate - chance > 0.05 else 'negligible'})")

    print("\n=== TRAIN: file_id contiguity ===")
    d1, ov, nusers, ranges = contiguity_analysis(tr)
    print(f"  consecutive file_ids differing by exactly 1: {d1:.4f}")
    print(f"  users whose id-range overlaps another's: {ov}/{nusers}")
    print("  first few user id-ranges (min,max,count,user):")
    for r in ranges[:5]:
        print("   ", r)

    print("\n=== TEST: file_id contiguity (labels unavailable) ===")
    te = load_labels_by_user("test")
    d1t, ovt, nt, rt = contiguity_analysis(te)
    print(f"  consecutive file_ids differing by exactly 1: {d1t:.4f}")
    print(f"  users whose id-range overlaps another's: {ovt}/{nt}")

    print("\n=== combined train+test id-range interleaving check ===")
    allr = sorted([(min(f for f, _ in s), max(f for f, _ in s), "train", u) for u, s in tr.items()] +
                  [(min(f for f, _ in s), max(f for f, _ in s), "test", u) for u, s in te.items()])
    inter = sum(1 for i in range(1, len(allr)) if allr[i][0] <= allr[i - 1][1])
    print(f"  overlapping ranges across ALL users: {inter}/{len(allr)}")
    print("  -> if ~0, file_id blocks are per-user contiguous (train & test separable by id)")


if __name__ == "__main__":
    main()

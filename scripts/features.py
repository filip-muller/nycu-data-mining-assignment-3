"""
Feature extraction for the HAR accelerometer dataset.

Turns each 300-row (5-minute @ 1 Hz) sequence into ONE fixed-length feature
vector, suitable for classical ML (LightGBM / RandomForest).

Design notes (see also the brainstorm / report plan):
  - Raw per-second columns: mean_{x,y,z} (orientation = gravity + slow motion),
    std_{x,y,z} (sub-second motion intensity).
  - We first derive per-second signals (magnitudes, orientation angles), then
    aggregate each signal over the 300 seconds with distributional stats, and
    finally add temporal / dynamics features that depend on row ORDER.

Feature groups (toggleable for ablations -> report Q2 & Q4):
  base        : distributional stats of the 6 raw columns
  derived     : distributional stats of derived per-second signals
                (mean_mag, std_mag, orientation angles, ...)
  temporal    : order-aware features (active fraction, run lengths,
                autocorrelation, mean-crossings, transition energy)
  spectral    : FFT-based features on per-second signals
  chunks      : coarse temporal profile (split window into N chunks)
  crossaxis   : axis-pair correlations, signal magnitude area

Usage:
  from scripts.features import build_dataset
  Xtr, ytr, groups, feat_names = build_dataset("train")
  Xte, _,   ids_te, _          = build_dataset("test")

CLI (build + cache parquet):
  python3 scripts/features.py
"""

import glob
import os
from collections import OrderedDict

import numpy as np
import pandas as pd

TRAIN_GLOB = "data/train/train/User_*/*.csv"
TEST_GLOB = "data/test/test/User_*/*.csv"
RAW_COLS = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z"]
CACHE_DIR = "data/features"

# Which feature groups to compute. Flip these for ablations.
DEFAULT_GROUPS = ("base", "derived", "temporal", "spectral", "chunks", "crossaxis", "anisotropy")

N_CHUNKS = 5            # coarse temporal profile: 300s -> 5 x 60s
AUTOCORR_LAGS = (1, 2, 5, 10)
# Absolute std_mag (g) thresholds for time-above-threshold features. Chosen to
# straddle the per-class motion-intensity ladder seen in EDA (medians ~0.01-0.3 g).
MOTION_THRESHOLDS = (0.02, 0.05, 0.1, 0.2, 0.4)
ACTIVE_THRESHOLD = 0.05  # "in motion" cut for run-length features


# ----------------------------------------------------------------------------
# distributional summary of a 1-D signal over the window
# ----------------------------------------------------------------------------
def _dist_stats(sig, prefix, out):
    """Order-free distributional statistics of a 1-D array."""
    out[f"{prefix}_mean"] = np.mean(sig)
    out[f"{prefix}_std"] = np.std(sig)
    out[f"{prefix}_min"] = np.min(sig)
    out[f"{prefix}_max"] = np.max(sig)
    out[f"{prefix}_range"] = out[f"{prefix}_max"] - out[f"{prefix}_min"]
    p10, p25, p50, p75, p90 = np.percentile(sig, [10, 25, 50, 75, 90])
    out[f"{prefix}_p10"] = p10
    out[f"{prefix}_p25"] = p25
    out[f"{prefix}_median"] = p50
    out[f"{prefix}_p75"] = p75
    out[f"{prefix}_p90"] = p90
    out[f"{prefix}_iqr"] = p75 - p25
    out[f"{prefix}_rms"] = np.sqrt(np.mean(sig ** 2))
    out[f"{prefix}_mad"] = np.mean(np.abs(sig - p50))
    # shape (guard against zero variance)
    s = out[f"{prefix}_std"]
    if s > 1e-9:
        z = (sig - out[f"{prefix}_mean"]) / s
        out[f"{prefix}_skew"] = np.mean(z ** 3)
        out[f"{prefix}_kurt"] = np.mean(z ** 4) - 3.0
    else:
        out[f"{prefix}_skew"] = 0.0
        out[f"{prefix}_kurt"] = 0.0


def _autocorr(sig, lag):
    """Pearson autocorrelation at a given lag; 0 if degenerate."""
    if lag >= len(sig):
        return 0.0
    a = sig[:-lag]
    b = sig[lag:]
    a = a - a.mean()
    b = b - b.mean()
    denom = np.sqrt((a ** 2).sum() * (b ** 2).sum())
    if denom < 1e-12:
        return 0.0
    return float((a * b).sum() / denom)


def _longest_run(mask):
    """Longest contiguous run of True in a boolean array."""
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        if cur > best:
            best = cur
    return best


# ----------------------------------------------------------------------------
# main per-file feature builder
# ----------------------------------------------------------------------------
def extract_features(df, groups=DEFAULT_GROUPS):
    """df: one file's rows (already time-ordered). Returns OrderedDict of features."""
    df = df.sort_values("index")
    mx = df["mean_x"].to_numpy(dtype=np.float64)
    my = df["mean_y"].to_numpy(dtype=np.float64)
    mz = df["mean_z"].to_numpy(dtype=np.float64)
    sx = df["std_x"].to_numpy(dtype=np.float64)
    sy = df["std_y"].to_numpy(dtype=np.float64)
    sz = df["std_z"].to_numpy(dtype=np.float64)
    n = len(df)

    out = OrderedDict()

    # --- base: distributional stats of the 6 raw columns ---
    if "base" in groups:
        for sig, name in zip([mx, my, mz, sx, sy, sz], RAW_COLS):
            _dist_stats(sig, name, out)

    # --- derived per-second signals ---
    mean_mag = np.sqrt(mx ** 2 + my ** 2 + mz ** 2)
    std_mag = np.sqrt(sx ** 2 + sy ** 2 + sz ** 2)
    eps = 1e-8
    # orientation: angle of gravity vector wrt each axis (radians), invariant to sign-free magnitude
    ang_x = np.arccos(np.clip(mx / (mean_mag + eps), -1, 1))
    ang_y = np.arccos(np.clip(my / (mean_mag + eps), -1, 1))
    ang_z = np.arccos(np.clip(mz / (mean_mag + eps), -1, 1))
    mean_dev = mean_mag - 1.0  # deviation from pure gravity

    if "derived" in groups:
        for sig, name in zip(
            [mean_mag, std_mag, mean_dev, ang_x, ang_y, ang_z],
            ["mean_mag", "std_mag", "mean_dev", "ang_x", "ang_y", "ang_z"],
        ):
            _dist_stats(sig, name, out)

    # --- temporal / dynamics (order-aware) ---
    if "temporal" in groups:
        # time-above-threshold at several ABSOLUTE motion levels (in g).
        # Encodes the still -> light -> medium -> vigorous motion ladder that
        # separates classes 0/1/2/3 (class 2 is the "medium motion" class).
        for thr in MOTION_THRESHOLDS:
            out[f"frac_above_{thr}"] = float((std_mag > thr).mean())
        # longest contiguous active / still run, using a fixed "light motion" cut
        active = std_mag > ACTIVE_THRESHOLD
        out["active_frac"] = float(active.mean())
        out["active_longest_run"] = _longest_run(active) / n
        out["still_longest_run"] = _longest_run(~active) / n
        # mean-crossings of std_mag (how often motion crosses its own mean)
        c = std_mag - std_mag.mean()
        out["stdmag_mean_crossings"] = float(np.sum(np.abs(np.diff(np.sign(c))) > 0)) / n
        # transition energy: how fast orientation changes second-to-second
        dmx, dmy, dmz = np.diff(mx), np.diff(my), np.diff(mz)
        trans = np.sqrt(dmx ** 2 + dmy ** 2 + dmz ** 2)
        out["orient_change_mean"] = float(trans.mean())
        out["orient_change_max"] = float(trans.max()) if len(trans) else 0.0
        out["orient_change_std"] = float(trans.std())
        # autocorrelation of motion intensity at several lags (gait periodicity)
        for lag in AUTOCORR_LAGS:
            out[f"stdmag_autocorr_lag{lag}"] = _autocorr(std_mag, lag)
        # linear trend (slope) of motion intensity over the window
        t = np.arange(n)
        out["stdmag_slope"] = float(np.polyfit(t, std_mag, 1)[0]) if n > 1 else 0.0

    # --- spectral: FFT on per-second motion intensity and orientation ---
    if "spectral" in groups:
        for sig, name in zip([std_mag, mean_mag], ["stdmag", "meanmag"]):
            s = sig - sig.mean()
            spec = np.abs(np.fft.rfft(s)) ** 2
            spec = spec[1:]  # drop DC
            if spec.sum() > 1e-12 and len(spec) > 0:
                freqs = np.fft.rfftfreq(n, d=1.0)[1:]  # Hz (1 Hz sampling)
                p = spec / spec.sum()
                out[f"{name}_peak_freq"] = float(freqs[np.argmax(spec)])
                out[f"{name}_peak_power"] = float(spec.max() / (spec.sum() + eps))
                out[f"{name}_spec_entropy"] = float(-np.sum(p * np.log(p + eps)))
                out[f"{name}_spec_centroid"] = float(np.sum(freqs * p))
            else:
                out[f"{name}_peak_freq"] = 0.0
                out[f"{name}_peak_power"] = 0.0
                out[f"{name}_spec_entropy"] = 0.0
                out[f"{name}_spec_centroid"] = 0.0

    # --- chunks: coarse temporal profile (mean/std of std_mag & mean_mag per chunk) ---
    if "chunks" in groups:
        for sig, name in zip([std_mag, mean_mag], ["stdmag", "meanmag"]):
            for i, c in enumerate(np.array_split(sig, N_CHUNKS)):
                out[f"{name}_chunk{i}_mean"] = float(c.mean())
                out[f"{name}_chunk{i}_std"] = float(c.std())

    # --- cross-axis ---
    if "crossaxis" in groups:
        stk = np.vstack([mx, my, mz])
        cm = np.corrcoef(stk)
        out["corr_mx_my"] = float(cm[0, 1]) if np.isfinite(cm[0, 1]) else 0.0
        out["corr_mx_mz"] = float(cm[0, 2]) if np.isfinite(cm[0, 2]) else 0.0
        out["corr_my_mz"] = float(cm[1, 2]) if np.isfinite(cm[1, 2]) else 0.0
        out["sma"] = float(np.mean(np.abs(mx) + np.abs(my) + np.abs(mz)))

    # --- anisotropy: WHICH axis carries the motion (std_y is class-2's signature) ---
    if "anisotropy" in groups:
        eps2 = 1e-6
        denom = std_mag + eps2
        # per-second fraction of motion energy in each axis, summarized over window
        for sig, ax in zip([sx, sy, sz], ["x", "y", "z"]):
            frac = sig / denom
            out[f"motion_frac_{ax}_mean"] = float(frac.mean())
            out[f"motion_frac_{ax}_p90"] = float(np.percentile(frac, 90))
        # window-level axis ratios (robust medians)
        out["std_y_over_x"] = float(np.median(sy) / (np.median(sx) + eps2))
        out["std_y_over_z"] = float(np.median(sy) / (np.median(sz) + eps2))
        out["std_y_over_mag"] = float(np.median(sy) / (np.median(std_mag) + eps2))

    return out


# ----------------------------------------------------------------------------
# per-user (transductive) normalization
# ----------------------------------------------------------------------------
def per_user_normalize(X, users):
    """
    Standardize each feature WITHIN each user using robust stats (median / IQR)
    computed from that user's own files only.

    Rationale: train and test users are DISJOINT, and wrist orientation / motion
    scale differ per person (device mounting, body size). Centering each user by
    their own distribution removes that per-subject bias so the decision
    boundaries learned on train users transfer to unseen test users.

    Leakage-free: each user's normalization depends only on that user's feature
    rows (never labels), and users are wholly within one CV fold, so applying it
    up-front is identical to applying it per-fold and matches test-time usage.
    """
    Xn = X.copy()
    cols = Xn.columns
    vals = Xn.to_numpy()
    out = np.empty_like(vals)
    for u in np.unique(users):
        m = users == u
        block = vals[m]
        med = np.median(block, axis=0)
        q75, q25 = np.percentile(block, [75, 25], axis=0)
        iqr = q75 - q25
        scale = np.where(iqr < 1e-9, 1.0, iqr)
        out[m] = (block - med) / scale
    return pd.DataFrame(out, columns=cols, index=Xn.index)


# ----------------------------------------------------------------------------
# dataset assembly
# ----------------------------------------------------------------------------
def build_dataset(split, groups=DEFAULT_GROUPS, use_cache=True):
    """
    split: "train" or "test".
    Returns (X_df, y, users, file_ids, feat_names). For test, y is None.
    """
    cache = os.path.join(CACHE_DIR, f"{split}_{'-'.join(groups)}.parquet")
    if use_cache and os.path.exists(cache):
        tbl = pd.read_parquet(cache)
        feat_names = [c for c in tbl.columns if c not in ("label", "user", "file_id")]
        y = tbl["label"].to_numpy() if split == "train" else None
        return tbl[feat_names], y, tbl["user"].to_numpy(), tbl["file_id"].to_numpy(), feat_names

    pattern = TRAIN_GLOB if split == "train" else TEST_GLOB
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No files for split={split} ({pattern})")

    rows, labels, users, file_ids = [], [], [], []
    for f in files:
        df = pd.read_csv(f)
        feats = extract_features(df, groups)
        rows.append(feats)
        user = os.path.basename(os.path.dirname(f))
        users.append(user)
        file_ids.append(int(df["file_id"].iloc[0]))
        labels.append(int(df["label"].iloc[0]) if "label" in df.columns else -1)

    X = pd.DataFrame(rows)
    feat_names = list(X.columns)
    X = X.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    tbl = X.copy()
    tbl["user"] = users
    tbl["file_id"] = file_ids
    tbl["label"] = labels
    os.makedirs(CACHE_DIR, exist_ok=True)
    tbl.to_parquet(cache)
    print(f"[{split}] {len(files)} files -> {X.shape[1]} features  (cached: {cache})")

    y = np.array(labels) if split == "train" else None
    return X, y, np.array(users), np.array(file_ids), feat_names


if __name__ == "__main__":
    for split in ("train", "test"):
        X, y, users, file_ids, names = build_dataset(split, use_cache=False)
        print(f"{split}: X={X.shape}  n_features={len(names)}")
    print("feature names sample:", names[:15], "...")

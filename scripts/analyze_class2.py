"""
Diagnostic: why is class 2 hard, and how can we separate it?

Class 2 (358 files) has OOF F1 ~0.20 and leaks mostly into class 1 (and class 3).
This script investigates:
  1. Which features most separate class 2 from class 1 (and from class 3)?
     -> standardized mean differences (Cohen's-d style) + mutual information.
  2. How separable ARE they in principle? Train a binary LightGBM
     (2-vs-1 and 2-vs-3) with GroupKFold and report achievable macro-F1.
  3. What do class-2 windows look like physically (raw-signal summaries)?

Run:  python3 scripts/analyze_class2.py
"""

import os
import sys

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.feature_selection import mutual_info_classif

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.features import build_dataset


def standardized_diff(X, y, a, b):
    """Cohen's-d-like standardized mean difference for each feature: class a vs b."""
    Xa, Xb = X[y == a], X[y == b]
    ma, mb = Xa.mean(0), Xb.mean(0)
    sd = np.sqrt((Xa.var(0) + Xb.var(0)) / 2.0) + 1e-9
    return (ma - mb) / sd


def binary_cv(X, y, users, a, b):
    """GroupKFold binary classifier a-vs-b; returns mean macro-F1 over folds."""
    mask = np.isin(y, [a, b])
    Xb_, yb_, gb_ = X[mask], (y[mask] == a).astype(int), users[mask]
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    f1s = []
    for tr, va in skf.split(Xb_, yb_, groups=gb_):
        m = lgb.LGBMClassifier(
            objective="binary", n_estimators=500, learning_rate=0.05,
            num_leaves=31, class_weight="balanced", n_jobs=-1, verbose=-1, seed=42,
        )
        m.fit(Xb_[tr], yb_[tr], eval_set=[(Xb_[va], yb_[va])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        pred = m.predict(Xb_[va])
        f1s.append(f1_score(yb_[va], pred, average="macro"))
    return np.mean(f1s)


def main():
    X_df, y, users, _, names = build_dataset("train")
    X = X_df.to_numpy()
    names = np.array(names)
    print(f"X={X.shape}  class counts={np.bincount(y)}")

    # ---- 1. top separating features: class 2 vs class 1 ----
    d21 = standardized_diff(X, y, 2, 1)
    order = np.argsort(-np.abs(d21))
    print("\n=== top features separating class 2 vs class 1 (|Cohen's d|) ===")
    for i in order[:15]:
        print(f"  {names[i]:30s}  d={d21[i]:+.3f}  "
              f"mean2={X[y==2][:,i].mean():+.4f}  mean1={X[y==1][:,i].mean():+.4f}")

    # ---- class 2 vs class 3 ----
    d23 = standardized_diff(X, y, 2, 3)
    order3 = np.argsort(-np.abs(d23))
    print("\n=== top features separating class 2 vs class 3 (|Cohen's d|) ===")
    for i in order3[:10]:
        print(f"  {names[i]:30s}  d={d23[i]:+.3f}  "
              f"mean2={X[y==2][:,i].mean():+.4f}  mean3={X[y==3][:,i].mean():+.4f}")

    # ---- 2. mutual information for class-2 vs rest ----
    y2 = (y == 2).astype(int)
    mi = mutual_info_classif(X, y2, random_state=42)
    mi_order = np.argsort(-mi)
    print("\n=== top features by MI for (class 2 vs rest) ===")
    for i in mi_order[:15]:
        print(f"  {names[i]:30s}  MI={mi[i]:.4f}")

    # ---- 3. how separable in principle (binary CV) ----
    print("\n=== binary GroupKFold separability (achievable macro-F1) ===")
    print(f"  class 2 vs 1: {binary_cv(X, y, users, 2, 1):.4f}")
    print(f"  class 2 vs 3: {binary_cv(X, y, users, 2, 3):.4f}")
    print(f"  class 2 vs rest: {binary_cv(X, y, users, 2, -1) if False else 'see below'}")
    # 2-vs-rest
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    f1s = []
    for tr, va in skf.split(X, y2, groups=users):
        m = lgb.LGBMClassifier(objective="binary", n_estimators=800, learning_rate=0.05,
                               num_leaves=63, class_weight="balanced", n_jobs=-1,
                               verbose=-1, seed=42)
        m.fit(X[tr], y2[tr], eval_set=[(X[va], y2[va])],
              callbacks=[lgb.early_stopping(50, verbose=False)])
        f1s.append(f1_score(y2[va], m.predict(X[va]), average="macro"))
    print(f"  class 2 vs rest (binary OvR): macro-F1={np.mean(f1s):.4f}")

    # ---- 4. physical profile of class 2 vs neighbors ----
    print("\n=== physical profile (mean of key signals per class) ===")
    key = [n for n in ["stdmag_mean", "stdmag_p90", "mean_mag_mean", "active_frac",
                       "orient_change_mean", "stdmag_autocorr_lag1", "stdmag_peak_freq",
                       "ang_z_mean", "sma"] if n in names]
    ki = [int(np.where(names == k)[0][0]) for k in key]
    prof = pd.DataFrame(
        {k: [X[y == c][:, i].mean() for c in range(6)] for k, i in zip(key, ki)},
        index=[f"class{c}" for c in range(6)],
    )
    print(prof.round(4).T)


if __name__ == "__main__":
    main()

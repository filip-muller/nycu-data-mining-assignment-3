"""
Reproduces every number and figure used in the report.

Outputs:
  plots/results.json     - all metrics referenced in the text
  plots/*.png            - figures

Sections:
  A. EDA figures (class imbalance, the per-class "motion ladder")
  B. Naive baselines (majority, logistic regression) - honest GroupKFold
  C. Feature-group ablation (LightGBM, honest GroupKFold, argmax)
  D. Model comparison (LGBM / XGB / blend): argmax vs honest threshold tuning
  E. Temporal: transition matrix + adjacency, and the (null) effect of smoothing
  F. Final-model diagnostics (confusion matrix, threshold-tuning per-class)

Run:  python3 scripts/report_experiments.py
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.features import build_dataset
from scripts.train import make_model, fit_fold, LGB_PARAMS  # noqa: F401
from scripts.threshold_tuning import tune_weights, apply_weights
from scripts.smooth import learn_transition_matrix, smooth_sequences

NUM_CLASSES = 6
N_FOLDS = 5
SEED = 42
PLOTS = "plots"
GROUPS_ORDER = ["base", "derived", "temporal", "spectral", "chunks", "crossaxis", "anisotropy"]
plt.rcParams.update({"figure.dpi": 130, "font.size": 11})


def oof_only(model_name, X, y, users, sample_w, skf):
    """Out-of-fold probabilities (no test prediction)."""
    oof = np.zeros((len(y), NUM_CLASSES))
    for tr, va in skf.split(np.zeros(len(y)), y, groups=users):
        m = make_model(model_name)
        fit_fold(model_name, m, X.iloc[tr], y[tr], sample_w[tr], X.iloc[va], y[va])
        oof[va] = m.predict_proba(X.iloc[va])
    return oof


def honest_tuned_f1(proba, y, users, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    pred = np.zeros(len(y), dtype=int)
    for tr, va in gkf.split(proba, y, groups=users):
        w, _ = tune_weights(proba[tr], y[tr])
        pred[va] = apply_weights(proba[va], w)
    return f1_score(y, pred, average="macro")


def main():
    os.makedirs(PLOTS, exist_ok=True)
    res = {}
    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    # full feature set (cached)
    X, y, users, fids, names = build_dataset("train")
    sample_w = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y)[y]
    counts = np.bincount(y, minlength=NUM_CLASSES)
    res["class_counts"] = counts.tolist()
    res["n_train_files"] = int(len(y))
    res["n_features"] = int(X.shape[1])
    print("class counts:", counts)

    # ---------- A. EDA figures ----------
    # class distribution
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    bars = ax.bar(range(NUM_CLASSES), counts, color="#4C72B0")
    for i, c in enumerate(counts):
        ax.text(i, c + 40, f"{100*c/len(y):.1f}%", ha="center", fontsize=9)
    ax.set_xlabel("activity label"); ax.set_ylabel("# windows")
    ax.set_title("Class distribution (train)")
    fig.tight_layout(); fig.savefig(f"{PLOTS}/fig_class_distribution.png"); plt.close(fig)

    # motion ladder: std_mag_mean and orient_change_mean per class
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ax, col, title in [(axes[0], "std_mag_mean", "Mean motion intensity"),
                           (axes[1], "orient_change_mean", "Orientation change rate")]:
        data = [X[col].to_numpy()[y == c] for c in range(NUM_CLASSES)]
        ax.boxplot(data, showfliers=False, positions=range(NUM_CLASSES))
        ax.set_xlabel("label"); ax.set_title(title); ax.set_xticklabels(range(NUM_CLASSES))
    axes[0].set_ylabel("value")
    fig.suptitle("Per-class motion ladder (class 2 sits between 1 and 3)")
    fig.tight_layout(); fig.savefig(f"{PLOTS}/fig_motion_ladder.png"); plt.close(fig)

    # ---------- B. Naive baselines (honest GroupKFold, argmax) ----------
    print("\n[B] naive baselines")
    # majority class
    maj = np.full(len(y), counts.argmax())
    res["baseline_majority"] = f1_score(y, maj, average="macro")
    # logistic regression (full features), grouped CV
    gkf = GroupKFold(n_splits=N_FOLDS)
    lr_pred = np.zeros(len(y), dtype=int)
    for tr, va in gkf.split(X, y, groups=users):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))
        clf.fit(X.iloc[tr], y[tr])
        lr_pred[va] = clf.predict(X.iloc[va])
    res["baseline_logreg"] = f1_score(y, lr_pred, average="macro")
    print("  majority:", round(res["baseline_majority"], 4),
          " logreg:", round(res["baseline_logreg"], 4))

    # ---------- C. Feature-group ablation (LightGBM, argmax honest CV) ----------
    print("\n[C] feature-group ablation (incremental)")
    ablation = []
    for k in range(1, len(GROUPS_ORDER) + 1):
        subset = tuple(GROUPS_ORDER[:k])
        Xs, ys, us, _, _ = build_dataset("train", groups=subset)
        sw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=ys)[ys]
        oof = oof_only("lgbm", Xs, ys, us, sw, skf)
        f1 = f1_score(ys, oof.argmax(1), average="macro")
        ablation.append({"groups": "+".join(subset), "added": GROUPS_ORDER[k - 1],
                         "n_features": int(Xs.shape[1]), "macro_f1": float(f1)})
        print(f"  +{GROUPS_ORDER[k-1]:10s} ({Xs.shape[1]:3d} feats): {f1:.4f}")
    res["feature_ablation"] = ablation

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    labels = [a["added"] for a in ablation]
    vals = [a["macro_f1"] for a in ablation]
    ax.plot(range(len(vals)), vals, "-o", color="#4C72B0")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(["+" + l for l in labels], rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("OOF macro-F1"); ax.set_title("Cumulative feature-group ablation (LightGBM, argmax)")
    fig.tight_layout(); fig.savefig(f"{PLOTS}/fig_feature_ablation.png"); plt.close(fig)

    # ---------- D. Model comparison + threshold tuning ----------
    print("\n[D] model comparison (full features)")
    model_rows = {}
    oof_store = {}
    # reuse saved artifacts when available (xgb, blend), compute lgbm fresh
    for mname in ["lgbm", "xgb", "blend"]:
        art = f"data/preds/{mname}.npz"
        if os.path.exists(art):
            oof = np.load(art, allow_pickle=True)["oof_pred"]
        elif mname == "lgbm":
            oof = oof_only("lgbm", X, y, users, sample_w, skf)
        else:
            continue
        oof_store[mname] = oof
        argm = f1_score(y, oof.argmax(1), average="macro")
        hon = honest_tuned_f1(oof, y, users)
        model_rows[mname] = {"argmax": float(argm), "tuned_honest": float(hon)}
        print(f"  {mname:6s} argmax={argm:.4f}  tuned(honest)={hon:.4f}")
    res["model_comparison"] = model_rows

    # ---------- E. Temporal structure ----------
    print("\n[E] temporal structure")
    A = learn_transition_matrix(y, users, fids)
    res["transition_diag"] = np.round(np.diag(A), 3).tolist()
    # adjacency rate vs chance
    adj_same = adj_tot = 0
    chance = []
    for u in np.unique(users):
        m = np.where(users == u)[0]
        seq = y[m][np.argsort(fids[m])]
        adj_same += int((seq[1:] == seq[:-1]).sum()); adj_tot += len(seq) - 1
        p = np.bincount(seq, minlength=NUM_CLASSES) / len(seq)
        chance.append((p ** 2).sum())
    res["adjacency_same_rate"] = adj_same / adj_tot
    res["adjacency_chance"] = float(np.mean(chance))
    print(f"  adjacency same-label rate={res['adjacency_same_rate']:.3f} "
          f"chance={res['adjacency_chance']:.3f}")

    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    im = ax.imshow(A, cmap="viridis", vmin=0, vmax=1)
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{A[i,j]:.2f}", ha="center", va="center",
                    color="white" if A[i, j] < 0.6 else "black", fontsize=8)
    ax.set_xlabel("to label"); ax.set_ylabel("from label")
    ax.set_title("Window-to-window transition matrix")
    fig.colorbar(im, fraction=0.046); fig.tight_layout()
    fig.savefig(f"{PLOTS}/fig_transition_matrix.png"); plt.close(fig)

    # smoothing effect on the blend (honest): argmax before/after
    if "blend" in oof_store:
        prior = counts / counts.sum()
        sm = smooth_sequences(oof_store["blend"], users, fids, A, beta=1.0, prior=prior,
                              decode="posterior", prior_div=True)
        res["smoothing_blend"] = {
            "argmax_before": float(f1_score(y, oof_store["blend"].argmax(1), average="macro")),
            "argmax_after": float(f1_score(y, sm.argmax(1), average="macro")),
            "tuned_honest_after": float(honest_tuned_f1(sm, y, users)),
        }
        print("  smoothing(blend):", {k: round(v, 4) for k, v in res["smoothing_blend"].items()})

    # ---------- F. Final-model diagnostics (blend) ----------
    if "blend" in oof_store:
        oof = oof_store["blend"]
        w, _ = tune_weights(oof, y)
        res["final_weights"] = np.round(w, 3).tolist()
        pred_arg = oof.argmax(1)
        pred_tun = apply_weights(oof, w)
        res["final_perclass_argmax"] = np.round(f1_score(y, pred_arg, average=None), 3).tolist()
        res["final_perclass_tuned"] = np.round(f1_score(y, pred_tun, average=None), 3).tolist()

        cm = confusion_matrix(y, pred_arg, normalize="true")
        fig, ax = plt.subplots(figsize=(4.6, 3.8))
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, f"{cm[i,j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title("Blend confusion matrix (row-normalized)")
        fig.colorbar(im, fraction=0.046); fig.tight_layout()
        fig.savefig(f"{PLOTS}/fig_confusion_blend.png"); plt.close(fig)

        # per-class F1 argmax vs tuned
        fig, ax = plt.subplots(figsize=(6.0, 3.4))
        xx = np.arange(NUM_CLASSES)
        fa = f1_score(y, pred_arg, average=None)
        ft = f1_score(y, pred_tun, average=None)
        ax.bar(xx - 0.2, fa, 0.4, label="argmax", color="#C44E52")
        ax.bar(xx + 0.2, ft, 0.4, label="threshold-tuned", color="#4C72B0")
        ax.set_xlabel("label"); ax.set_ylabel("F1"); ax.set_xticks(xx)
        ax.set_title("Per-class F1: argmax vs threshold tuning (blend)")
        ax.legend(); fig.tight_layout()
        fig.savefig(f"{PLOTS}/fig_tuning_perclass.png"); plt.close(fig)

    with open(f"{PLOTS}/results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nsaved -> {PLOTS}/results.json and figures")


if __name__ == "__main__":
    main()

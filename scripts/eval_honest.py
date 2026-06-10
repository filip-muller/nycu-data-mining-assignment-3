"""
Honest (nested, group-aware) evaluation of threshold tuning + smoothing.

WHY: tuning per-class weights on the SAME OOF we score is optimistic. We saw it
bite — smoothed+tuned looked +0.012 better on OOF but was -0.014 worse on the
Kaggle LB. This script measures the HONEST gain by nested CV: weights are tuned
on a subset of users and evaluated on held-out users, so the score reflects
generalization, not OOF overfitting.

It compares, on a saved prediction artifact:
  - raw argmax
  - tuned (optimistic: tune on all OOF, score all OOF)   <- what we did before
  - tuned (honest: nested GroupKFold over users)
  - the same three after HMM smoothing, with prior_div on/off

Use this to decide what to actually submit.

Run:  python3 scripts/eval_honest.py --artifact data/preds/xgb.npz
"""

import argparse
import os
import sys

import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.threshold_tuning import tune_weights, apply_weights
from scripts.smooth import learn_transition_matrix, smooth_sequences

NUM_CLASSES = 6


def honest_tuned_f1(proba, y, users, n_splits=5, **tune_kw):
    """Nested: tune weights on train users, predict held-out users. Returns
    (honest_macro_f1, mean_weight_vector)."""
    gkf = GroupKFold(n_splits=n_splits)
    pred = np.zeros(len(y), dtype=int)
    wsum = np.zeros(NUM_CLASSES)
    for tr, va in gkf.split(proba, y, groups=users):
        w, _ = tune_weights(proba[tr], y[tr], n_classes=NUM_CLASSES, **tune_kw)
        pred[va] = apply_weights(proba[va], w)
        wsum += w
    return f1_score(y, pred, average="macro"), wsum / n_splits


def optimistic_tuned_f1(proba, y, **tune_kw):
    w, f1 = tune_weights(proba, y, n_classes=NUM_CLASSES, **tune_kw)
    return f1, w


def report(name, proba, y, users):
    raw = f1_score(y, proba.argmax(1), average="macro")
    opt_f1, opt_w = optimistic_tuned_f1(proba, y)
    hon_f1, hon_w = honest_tuned_f1(proba, y, users)
    print(f"\n[{name}]")
    print(f"  argmax            : {raw:.4f}")
    print(f"  tuned (optimistic): {opt_f1:.4f}   weights={np.round(opt_w,2)}")
    print(f"  tuned (HONEST)    : {hon_f1:.4f}   mean weights={np.round(hon_w,2)}")
    # honest tuning with a capped grid (regularized — discourages extreme weights)
    capped = np.array([0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0])
    hon_c_f1, hon_c_w = honest_tuned_f1(proba, y, users, grid=capped)
    print(f"  tuned (HONEST,cap): {hon_c_f1:.4f}   mean weights={np.round(hon_c_w,2)}")
    return {"argmax": raw, "opt": opt_f1, "honest": hon_f1, "honest_cap": hon_c_f1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="data/preds/xgb.npz")
    args = ap.parse_args()

    d = np.load(args.artifact, allow_pickle=True)
    oof, y = d["oof_pred"], d["y"]
    users, fids = d["tr_users"], d["tr_file_ids"]
    prior = np.bincount(y, minlength=NUM_CLASSES) / len(y)
    A = learn_transition_matrix(y, users, fids)

    print(f"artifact: {args.artifact}")
    report("no smoothing", oof, y, users)

    for pdiv in (True, False):
        sm = smooth_sequences(oof, users, fids, A, beta=1.0, prior=prior,
                              decode="posterior", prior_div=pdiv)
        report(f"smoothed (beta=1, prior_div={pdiv})", sm, y, users)


if __name__ == "__main__":
    main()

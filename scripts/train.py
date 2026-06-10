"""
Gradient-boosted-tree trainer for the HAR task — LightGBM or XGBoost.

Same pipeline for both backends:
  - subject-independent CV (StratifiedGroupKFold by user)
  - "balanced" sample weights to fight class imbalance (macro-F1)
  - bagged test predictions (average the K fold models)
  - per-class threshold tuning on OOF probabilities (scripts/threshold_tuning.py)
  - writes argmax + tuned submissions to submissions/

Usage:
  python3 scripts/train.py --model lgbm        # LightGBM (default)
  python3 scripts/train.py --model xgb         # XGBoost
  python3 scripts/train.py --model blend       # average LGBM + XGBoost probs
  python3 scripts/train.py --model blend --user-norm   # + per-user normalization
  python3 scripts/train.py --model xgb --no-submission
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.features import build_dataset, DEFAULT_GROUPS, per_user_normalize
from scripts.threshold_tuning import tune_weights, apply_weights

N_FOLDS = 5
SEED = 42
NUM_CLASSES = 6
EARLY_STOP = 100
PRED_DIR = "data/preds"  # saved OOF/test probability artifacts for smoothing

LGB_PARAMS = dict(
    objective="multiclass",
    num_class=NUM_CLASSES,
    learning_rate=0.05,
    num_leaves=63,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    min_child_samples=30,
    n_estimators=2000,
    n_jobs=-1,
    verbose=-1,
    seed=SEED,
)

# XGBoost analogues of the LightGBM knobs:
#   num_leaves(63) -> max_depth(6);  feature_fraction -> colsample_bytree;
#   bagging_fraction -> subsample;  min_child_samples -> min_child_weight.
XGB_PARAMS = dict(
    objective="multi:softprob",
    num_class=NUM_CLASSES,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    n_estimators=2000,
    tree_method="hist",
    eval_metric="mlogloss",
    early_stopping_rounds=EARLY_STOP,
    n_jobs=-1,
    verbosity=0,
    random_state=SEED,
)


def make_model(name):
    """Return a fresh sklearn-API estimator for the chosen backend."""
    if name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(**LGB_PARAMS)
    if name == "xgb":
        import xgboost as xgb
        return xgb.XGBClassifier(**XGB_PARAMS)
    raise ValueError(f"unknown model '{name}' (use 'lgbm' or 'xgb')")


def fit_fold(name, model, Xtr, ytr, wtr, Xva, yva):
    """Backend-specific fit with early stopping; returns best_iteration."""
    if name == "lgbm":
        import lightgbm as lgb
        model.fit(Xtr, ytr, sample_weight=wtr,
                  eval_set=[(Xva, yva)], eval_metric="multi_logloss",
                  callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        return model.best_iteration_
    else:  # xgb — early_stopping_rounds is set on the constructor
        model.fit(Xtr, ytr, sample_weight=wtr,
                  eval_set=[(Xva, yva)], verbose=False)
        return getattr(model, "best_iteration", None)


def train_oof(model_name, X, y, users, sample_w, Xte, skf):
    """Train one backend across folds; return (oof_pred, test_pred) probabilities.
    test_pred is the average of the N fold models (bagging)."""
    oof_pred = np.zeros((len(y), NUM_CLASSES))
    test_pred = np.zeros((len(Xte), NUM_CLASSES))
    for fold, (tr, va) in enumerate(skf.split(X, y, groups=users)):
        model = make_model(model_name)
        best_it = fit_fold(model_name, model, X.iloc[tr], y[tr], sample_w[tr],
                           X.iloc[va], y[va])
        oof_pred[va] = model.predict_proba(X.iloc[va])
        test_pred += model.predict_proba(Xte) / N_FOLDS
        f1_fold = f1_score(y[va], oof_pred[va].argmax(1), average="macro")
        print(f"  [{model_name}] fold {fold}: macro-F1={f1_fold:.4f}  "
              f"best_iter={best_it}  val_users={len(set(users[va]))}")
    return oof_pred, test_pred


def run_cv(model_name="lgbm", groups=DEFAULT_GROUPS, make_submission=True,
           user_norm=False):
    X, y, users, tr_file_ids, feat_names = build_dataset("train", groups=groups)
    Xte, _, te_users, file_ids, _ = build_dataset("test", groups=groups)
    print(f"[{model_name}] train X={X.shape}  classes={np.bincount(y)}  "
          f"user_norm={user_norm}")

    if user_norm:
        # transductive: standardize each user by their OWN feature distribution
        X = per_user_normalize(X, users)
        Xte = per_user_normalize(Xte, te_users)

    # "balanced" sample weights (used by BOTH backends, so they're comparable)
    cw = compute_class_weight("balanced", classes=np.arange(NUM_CLASSES), y=y)
    sample_w = cw[y]

    skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

    if model_name == "blend":
        oof_l, test_l = train_oof("lgbm", X, y, users, sample_w, Xte, skf)
        oof_x, test_x = train_oof("xgb", X, y, users, sample_w, Xte, skf)
        oof_pred = (oof_l + oof_x) / 2.0
        test_pred = (test_l + test_x) / 2.0
        for nm, oof in [("lgbm", oof_l), ("xgb", oof_x)]:
            print(f"  component {nm} OOF macro-F1 (argmax): "
                  f"{f1_score(y, oof.argmax(1), average='macro'):.4f}")
    else:
        oof_pred, test_pred = train_oof(model_name, X, y, users, sample_w, Xte, skf)

    # ---- raw argmax ----
    oof_label = oof_pred.argmax(1)
    macro = f1_score(y, oof_label, average="macro")
    print(f"\n=== [{model_name}] OOF macro-F1 (argmax): {macro:.4f} ===")
    print("per-class F1:", np.round(f1_score(y, oof_label, average=None), 3))

    # ---- threshold-tuned ----
    w, macro_tuned = tune_weights(oof_pred, y, n_classes=NUM_CLASSES)
    oof_tuned = apply_weights(oof_pred, w)
    print(f"\n=== [{model_name}] OOF macro-F1 (tuned): {macro_tuned:.4f}   "
          f"weights={np.round(w, 3)} ===")
    print("per-class F1:", np.round(f1_score(y, oof_tuned, average=None), 3))
    print("\n" + classification_report(y, oof_tuned, digits=3))
    print("confusion matrix (rows=true):\n", confusion_matrix(y, oof_tuned))

    # ---- persist prediction artifacts for downstream sequence smoothing ----
    norm_tag = "_unorm" if user_norm else ""
    os.makedirs(PRED_DIR, exist_ok=True)
    art = os.path.join(PRED_DIR, f"{model_name}{norm_tag}.npz")
    np.savez(art,
             oof_pred=oof_pred, y=y, tr_users=users, tr_file_ids=tr_file_ids,
             test_pred=test_pred, te_users=te_users, te_file_ids=file_ids,
             weights=w)
    print(f"\nartifact -> {art}")

    if make_submission:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        os.makedirs("submissions", exist_ok=True)
        for tag, pred in [("argmax", test_pred.argmax(1)),
                          ("tuned", apply_weights(test_pred, w))]:
            sub = pd.DataFrame({"Id": file_ids, "Label": pred}).sort_values("Id")
            path = f"submissions/submission_{model_name}{norm_tag}_{tag}_{ts}.csv"
            sub.to_csv(path, index=False)
            print(f"submission ({tag}) -> {path}  label dist:",
                  np.bincount(pred, minlength=NUM_CLASSES))

    return macro, macro_tuned


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lgbm", "xgb", "blend"], default="lgbm")
    ap.add_argument("--user-norm", action="store_true",
                    help="per-user (transductive) feature normalization")
    ap.add_argument("--no-submission", action="store_true")
    args = ap.parse_args()
    run_cv(model_name=args.model, make_submission=not args.no_submission,
           user_norm=args.user_norm)

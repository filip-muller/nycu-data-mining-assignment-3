"""
Temporal sequence smoothing of per-window predictions (hybrid HMM).

Background (see scripts/investigate_ordering.py): within each user, files are
chronologically contiguous 5-minute windows and adjacent windows share a label
~89% of the time. The per-window classifier ignores this. We post-process its
probabilities along each user's window sequence to fix isolated errors.

Method — hybrid HMM with posterior (forward-backward) decoding:
  - states            : the 6 activity labels
  - transitions A[i,j]: P(label_t=j | label_{t-1}=i), learned from train label
                        sequences (per user, ordered by file_id), Laplace-smoothed.
                        A tunable strength beta scales log-transitions:
                        log A_eff = beta * log A  (beta=0 -> no temporal info;
                        beta=1 -> learned; beta>1 -> sharper / longer runs).
  - emissions         : classifier posteriors converted to SCALED LIKELIHOODS by
                        dividing by the class prior (standard hybrid trick) so the
                        imbalance prior isn't double-counted.
  - decoding          : forward-backward gives smoothed P(label_t | whole seq),
                        which stays probabilistic -> still threshold-tunable.
                        Viterbi (MAP path) also provided for comparison.

beta is selected by maximizing OOF macro-F1; the same beta + transition matrix
are applied to the test sequences. Per-class threshold weights are tuned AFTER
smoothing (on the smoothed OOF posteriors).

Usage:
  python3 scripts/smooth.py --artifact data/preds/xgb.npz
  python3 scripts/smooth.py --artifact data/preds/blend.npz --decode viterbi
"""

import argparse
import os
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report, confusion_matrix

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.threshold_tuning import tune_weights, apply_weights

NUM_CLASSES = 6
EPS = 1e-12


def learn_transition_matrix(y, users, file_ids, n_classes=NUM_CLASSES, laplace=1.0):
    """Count label->label transitions within each user (ordered by file_id)."""
    A = np.full((n_classes, n_classes), laplace, dtype=np.float64)
    for u in np.unique(users):
        m = users == u
        order = np.argsort(file_ids[m])
        seq = y[m][order]
        for a, b in zip(seq[:-1], seq[1:]):
            A[a, b] += 1.0
    A /= A.sum(axis=1, keepdims=True)
    return A


def _user_sequences(users, file_ids):
    """Yield (user, row_indices_in_time_order) for each user."""
    for u in np.unique(users):
        idx = np.where(users == u)[0]
        idx = idx[np.argsort(file_ids[idx])]
        yield u, idx


def forward_backward(log_em, log_A, log_pi):
    """Posterior P(state_t | all obs) for one sequence. Works in log space.
    log_em: (T, K) scaled-likelihood logs; returns (T, K) posteriors."""
    T, K = log_em.shape
    log_alpha = np.empty((T, K))
    log_beta = np.empty((T, K))
    log_alpha[0] = log_pi + log_em[0]
    for t in range(1, T):
        # alpha_t[j] = em_t[j] * sum_i alpha_{t-1}[i] A[i,j]
        log_alpha[t] = log_em[t] + _logsumexp_mat(log_alpha[t - 1][:, None] + log_A, axis=0)
    log_beta[T - 1] = 0.0
    for t in range(T - 2, -1, -1):
        log_beta[t] = _logsumexp_mat(log_A + (log_em[t + 1] + log_beta[t + 1])[None, :], axis=1)
    log_post = log_alpha + log_beta
    log_post -= _logsumexp_mat(log_post, axis=1, keepdims=True)
    return np.exp(log_post)


def viterbi(log_em, log_A, log_pi):
    """MAP state path for one sequence; returns hard labels (T,)."""
    T, K = log_em.shape
    delta = np.empty((T, K))
    psi = np.zeros((T, K), dtype=int)
    delta[0] = log_pi + log_em[0]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A  # (K_from, K_to)
        psi[t] = np.argmax(scores, axis=0)
        delta[t] = log_em[t] + scores[psi[t], np.arange(K)]
    path = np.empty(T, dtype=int)
    path[-1] = np.argmax(delta[-1])
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


def _logsumexp_mat(a, axis, keepdims=False):
    amax = np.max(a, axis=axis, keepdims=True)
    out = amax + np.log(np.sum(np.exp(a - amax), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def smooth_sequences(proba, users, file_ids, A, beta, prior, decode="posterior",
                     prior_div=True):
    """Apply HMM smoothing per user. Returns smoothed proba (posterior) or, for
    viterbi, one-hot of the MAP path. Order is preserved (same row indexing).

    prior_div=True uses the generatively-correct scaled likelihood
    (posterior/prior); False uses the classifier posterior directly as the
    emission (more stable downstream, avoids double-counting the prior via the
    transition matrix's stationary distribution)."""
    log_A = beta * np.log(A + EPS)
    log_pi = np.log(prior + EPS)
    if prior_div:
        log_em_all = np.log(proba + EPS) - np.log(prior + EPS)
    else:
        log_em_all = np.log(proba + EPS)
    out = np.zeros_like(proba)
    for _, idx in _user_sequences(users, file_ids):
        log_em = log_em_all[idx]
        if decode == "viterbi":
            path = viterbi(log_em, log_A, log_pi)
            out[idx] = np.eye(NUM_CLASSES)[path]
        else:
            out[idx] = forward_backward(log_em, log_A, log_pi)
    return out


def evaluate_beta(oof, y, users, file_ids, A, prior, betas, decode):
    """Grid-search beta on OOF macro-F1 (argmax after smoothing, no weights yet)."""
    results = []
    for b in betas:
        sm = smooth_sequences(oof, users, file_ids, A, b, prior, decode)
        f1 = f1_score(y, sm.argmax(1), average="macro")
        results.append((b, f1))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", default="data/preds/xgb.npz")
    ap.add_argument("--decode", choices=["posterior", "viterbi"], default="posterior")
    ap.add_argument("--no-submission", action="store_true")
    args = ap.parse_args()

    d = np.load(args.artifact, allow_pickle=True)
    oof, y = d["oof_pred"], d["y"]
    tr_users, tr_fids = d["tr_users"], d["tr_file_ids"]
    test_pred, te_users, te_fids = d["test_pred"], d["te_users"], d["te_file_ids"]

    prior = np.bincount(y, minlength=NUM_CLASSES) / len(y)
    A = learn_transition_matrix(y, tr_users, tr_fids)
    print(f"artifact: {args.artifact}   decode={args.decode}")
    print("transition matrix (rows=from):\n", np.round(A, 3))
    print("diagonal (self-transition):", np.round(np.diag(A), 3))

    base = f1_score(y, oof.argmax(1), average="macro")
    print(f"\nOOF macro-F1 (no smoothing, argmax): {base:.4f}")

    # ---- select beta on OOF ----
    betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    grid = evaluate_beta(oof, y, tr_users, tr_fids, A, prior, betas, args.decode)
    print("\nbeta sweep (OOF macro-F1, argmax after smoothing):")
    for b, f in grid:
        print(f"  beta={b:<4}  macro-F1={f:.4f}")
    best_beta = max(grid, key=lambda t: t[1])[0]
    print(f"  -> best beta = {best_beta}")

    # ---- smoothed OOF + threshold tuning ----
    oof_sm = smooth_sequences(oof, tr_users, tr_fids, A, best_beta, prior, args.decode)
    sm_argmax = f1_score(y, oof_sm.argmax(1), average="macro")
    w, sm_tuned = tune_weights(oof_sm, y, n_classes=NUM_CLASSES)
    oof_final = apply_weights(oof_sm, w)
    print(f"\n=== OOF macro-F1 smoothed (argmax): {sm_argmax:.4f} ===")
    print(f"=== OOF macro-F1 smoothed + tuned : {sm_tuned:.4f}   weights={np.round(w,3)} ===")
    print("per-class F1 (smoothed+tuned):", np.round(f1_score(y, oof_final, average=None), 3))
    print("\n" + classification_report(y, oof_final, digits=3))
    print("confusion matrix (rows=true):\n", confusion_matrix(y, oof_final))

    if not args.no_submission:
        test_sm = smooth_sequences(test_pred, te_users, te_fids, A, best_beta, prior, args.decode)
        os.makedirs("submissions", exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = os.path.splitext(os.path.basename(args.artifact))[0]
        for tag, pred in [("argmax", test_sm.argmax(1)),
                          ("tuned", apply_weights(test_sm, w))]:
            sub = pd.DataFrame({"Id": te_fids, "Label": pred}).sort_values("Id")
            path = f"submissions/submission_{base_name}_smooth-{args.decode}_{tag}_{ts}.csv"
            sub.to_csv(path, index=False)
            print(f"submission ({tag}) -> {path}  label dist:",
                  np.bincount(pred, minlength=NUM_CLASSES))


if __name__ == "__main__":
    main()

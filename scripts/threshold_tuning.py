"""
Decision-threshold tuning for macro-F1.

Plain argmax over class probabilities is optimal for accuracy, NOT for macro-F1
when classes are imbalanced: small classes (here class 2) get absorbed by their
larger neighbors. We instead predict

    pred = argmax_c ( w_c * p_c )

and search the per-class weight vector w that maximizes macro-F1 on out-of-fold
probabilities. The same w is then applied to test probabilities. Because w is
learned only from OOF predictions (subject-independent), it transfers honestly.

Optimization: coordinate ascent over a multiplicative grid per class, repeated
until no improvement. Cheap, deterministic, and robust for 6 classes.
"""

import numpy as np
from sklearn.metrics import f1_score


def apply_weights(proba, w):
    return (proba * w).argmax(1)


def tune_weights(proba, y, n_classes=6, grid=None, rounds=6, seed=0):
    """
    Coordinate-ascent search for per-class weights maximizing macro-F1.
    Returns (weights, best_macro_f1).
    """
    if grid is None:
        # Multiplicative candidates per class weight. Capped at 3x: honest nested
        # CV showed larger weights overfit the OOF and hurt the leaderboard
        # (a smoothed run tuned class-1 to 10x and lost -0.014 on Kaggle).
        grid = np.array([0.5, 0.67, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2.0, 2.5, 3.0])
    w = np.ones(n_classes)
    best = f1_score(y, apply_weights(proba, w), average="macro")

    order = list(range(n_classes))
    for _ in range(rounds):
        improved = False
        for c in order:
            base = w.copy()
            best_wc, best_f1 = w[c], best
            for g in grid:
                base[c] = g
                f1 = f1_score(y, apply_weights(proba, base), average="macro")
                if f1 > best_f1:
                    best_f1, best_wc = f1, g
            w[c] = best_wc
            if best_f1 > best:
                best, improved = best_f1, True
        if not improved:
            break
    return w, best


if __name__ == "__main__":
    # quick self-test on synthetic imbalanced data
    rng = np.random.RandomState(0)
    y = np.concatenate([np.zeros(900), np.ones(90), np.full(10, 2)]).astype(int)
    proba = rng.dirichlet(np.ones(3), size=len(y))
    # bias proba toward true class a bit
    proba[np.arange(len(y)), y] += 0.3
    proba /= proba.sum(1, keepdims=True)
    base = f1_score(y, proba.argmax(1), average="macro")
    w, tuned = tune_weights(proba, y, n_classes=3)
    print(f"base macro-F1={base:.3f}  tuned={tuned:.3f}  weights={w}")

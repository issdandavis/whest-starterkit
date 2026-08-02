"""estimator.py with the cross-fit's boolean masks replaced by contiguous slices.

WHY. Profiling the scored run showed effective compute C = F + lambda*R splitting as

    flops_used F   2.4700e10   identical across all ten MLPs, F/B = 0.0908, BELOW the floor
    residual R     0.1357 s    -> lambda*R = 1.36e10 = 35.5% of C
    multiplier     0.1407      instead of the 0.10 the estimator is written to hit

The FLOP budgeting is correct and the linear algebra is inside flopscope kernels (under 4%).
The third of the budget going to residual is Python-side numpy that no kernel is charged for
-- and at lambda = 1e11 FLOPs/sec, 0.14 seconds costs more score than eigh, svd and both Gram
products combined. Charged at F alone the same MSE scores 5.24e-07 against 7.41e-07 measured.

WHAT COSTS IT. _corrected cuts folds with a boolean mask over the antithetic pair id:

    pair = arange(n) % (n // 2);  te = pair % 2 == j;  tr = ~te
    Bt = B[tr];  ft = f[tr];  ... ;  f[te];  B[te]

Every one of those is a fancy-index gather that materialises a copy -- four per fold, eight
per MLP, over (6464, 257) and (6464, 256) float64. Then `Bt - mean(Bt)` copies again. That is
~50 MB of copying per MLP that produces no arithmetic anyone is charged for.

THE CHANGE, AND ONLY THIS CHANGE. Partners are rows i and i+n/2, so a block of pair ids is
two CONTIGUOUS row ranges rather than a stride. Cutting folds by pair-id block instead of
pair-id parity makes every gather a slice:

  - B[tr], f[tr] become two views each; centering allocates once instead of twice
  - f[te], B[te] disappear entirely -- the test means are sums over views, zero copies

The partition is still cut on pair id and still never splits a partner, so the exact-zero-mean
property that kills odd control variates is preserved. Draws are iid, so block and parity are
equally valid partitions; the estimate moves slightly because the folds differ, which is why
both MSE and residual are reported rather than residual alone.

Nothing else is touched. The RNG, the sample count, the forward pass, the analytic pass, the
prior and the blend are inherited unchanged, so rows[:-1] are byte-identical to estimator.py
and any difference in the scored layer is attributable to the fold partition alone.
"""

from __future__ import annotations

import flopscope.numpy as fnp

from estimator import _RIDGE_TAU
from estimator import Estimator as _Base


class Estimator(_Base):
    """Ridge cross-fit, folds cut as contiguous blocks so no gather copies."""

    def _corrected(self, B, f, prior, n):
        h = n // 2                      # row i and row i+h are antithetic partners
        k = h // 2                      # pair ids [0,k) -> fold 0, [k,h) -> fold 1
        est = fnp.zeros(f.shape[1])

        for j in range(2):
            # each side is TWO contiguous ranges: the pair-id block, and its partner block
            # shifted by h. Slices of a contiguous array are views, so none of this copies.
            lo, hi = (0, k) if j == 0 else (k, h)
            te = ((lo, hi), (lo + h, hi + h))
            tr = (((k, h), (k + h, n)) if j == 0 else ((0, k), (h, k + h)))

            B1, B2 = B[tr[0][0]:tr[0][1]], B[tr[1][0]:tr[1][1]]
            f1, f2 = f[tr[0][0]:tr[0][1]], f[tr[1][0]:tr[1][1]]
            m = (tr[0][1] - tr[0][0]) + (tr[1][1] - tr[1][0])

            # mean over the union of two views, without concatenating them
            mB = (fnp.sum(B1, axis=0) + fnp.sum(B2, axis=0)) / m
            mf = (fnp.sum(f1, axis=0) + fnp.sum(f2, axis=0)) / m

            Bc1, Bc2 = B1 - mB, B2 - mB
            fc1, fc2 = f1 - mf, f2 - mf

            # (A;B)^T (A;B) = A^T A + B^T B -- same FLOPs, no stacking temporary
            S = (Bc1.T @ Bc1 + Bc2.T @ Bc2) / m
            G = (Bc1.T @ fc1 + Bc2.T @ fc2) / m

            scale = fnp.trace(S) / S.shape[0]
            ridge = _RIDGE_TAU * scale
            C = fnp.linalg.solve(S + ridge * fnp.eye(S.shape[0]), G + ridge * prior)

            tB1, tB2 = B[te[0][0]:te[0][1]], B[te[1][0]:te[1][1]]
            tf1, tf2 = f[te[0][0]:te[0][1]], f[te[1][0]:te[1][1]]
            mt = (te[0][1] - te[0][0]) + (te[1][1] - te[1][0])
            mfte = (fnp.sum(tf1, axis=0) + fnp.sum(tf2, axis=0)) / mt
            mBte = (fnp.sum(tB1, axis=0) + fnp.sum(tB2, axis=0)) / mt

            est = est + (mfte - mBte @ C) / 2.0
        return est

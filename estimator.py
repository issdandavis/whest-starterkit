"""Sampling at the discount floor, corrected by a control variate computed from the weights.

MEASURED ON THE PUBLIC MINI SPLIT, final-layer MSE vs the shipped 1e9-sample reference,
multi-seed, every arm paying the same FLOP bill:

    ARC published covariance-propagation      8.40e-05
    analytic v1 (frozen, 0.59% of budget)     5.45e-05      score 5.45e-06
    plain MC at the floor                     6.88e-06      score 6.88e-07
    + |v| control variate                     6.19e-06
    + closed-form Jacobian prior              5.38e-06      score 5.38e-07
    + analytic blend                          4.90e-06      score 4.90e-07

THE BUDGET FACT THIS IS BUILT ON. Score is final_layer_mse * max(0.1, C/B) with B = 2.72e11,
so the multiplier is PINNED at its 0.1 floor for any C <= 2.72e10. The analytic estimator
spent 1.617e9 -- 0.59% of budget, 16.8x under the floor. Every FLOP up to the floor was free
and was being left on the table. Above the floor the score is invariant for a sampler (MSE
falls as 1/C, the multiplier rises as C), so the optimum sits exactly ON the floor, and the
only hard failure is C > B, ten times further out. This lands on the floor deliberately.

WHY THE SAMPLES ARE DRAWN IN ANTITHETIC PAIRS, and what that buys that is not obvious. Pairing
x with -x makes the sample mean of any ODD function exactly zero, to machine precision, in
every fold. That is not a variance reduction, it is an identity -- and it means every odd
control variate subtracts exactly nothing. Measured: the whitened linear basis scored
6.5135e-06 at k=64, k=128 and k=256, identical to five digits, because all of it is odd. Only
EVEN control variates can move the estimate at all. ReLU(v) = (v + |v|)/2, so the layer-1
variate is really |v|, and |v| (76% of plain) beats v^2 (98%) and |z| (133%): the rectifier's
own shape beats a borrowed one.

WHY THE COEFFICIENT MATRIX IS COMPUTED, NOT FITTED. The optimal control-variate coefficient is
Cov(g,g)^-1 Cov(g,f), which Stein's lemma identifies as the network's mean Jacobian from layer
1 to the output -- and that has a closed form, since the expected ReLU gate is exactly the
Phi(alpha) the analytic pass already computes at every layer:

    C_jac = W_2 diag(Phi_2) W_3 diag(Phi_3) ... W_32 diag(Phi_32)

Fitting that matrix instead means pinning 65,536 numbers with a few thousand samples, and the
measurements are unambiguous about how that ends: widening the fitted basis raised the in-fit
R^2 to its maximum (0.602) while making the answer WORSE than applying no correction at all
(116% of plain). Error in C is added straight into the estimate. So C_jac supplies the shape
for free and the data is only asked to pay for the deviation from it, via a ridge centred on
C_jac rather than on zero. Every block that was FITTED made things worse (+v^2 116%, +|z|
118%, +z^2 116%); the two things that helped were both COMPUTED.

A biased C costs nothing here: a control variate is unbiased for any coefficient matrix,
because the term subtracted has exactly zero mean. C only sets how much variance comes off. So
the analytic pass, retired as a mean predictor for being 8x worse than sampling, is free to be
wrong in a way that cannot damage accuracy.

ONLY THE FINAL LAYER IS CORRECTED. The leaderboard metric is final-layer MSE; all-layers is a
diagnostic. Regressing all 32 layers would cost 2*p*N*d*32 ~ 2.4e10 and double the bill for no
scored benefit, so intermediate layers use plain sample means (already 8x better than the
analytic there).

The frozen analytic fallback lives in estimator_v1_frozen.py and is not used at runtime.
"""

from __future__ import annotations

import flopscope as flops
import flopscope.numpy as fnp
from whestbench import BaseEstimator, SetupContext
from whestbench.domain import MLP

_RECURRENCE_ALPHA = 0.05        # two-term variance recurrence, swept on the mini split
_RIDGE_TAU = 1.0                # ridge toward C_jac; swept 0 -> inf, flat minimum near 1
_BLEND_W = 0.09                 # analytic share, fit leave-one-MLP-out
_FLOOR_FRACTION = 0.10          # the discount floor: score multiplier stops falling here
_SAFETY = 0.97                  # land just under the floor, not on the wrong side of it
_MIN_SAMPLES = 512              # below this, sampling loses to the analytic fallback
_MAX_ROWS = 40_000_000          # cap on n*width: guards memory on narrow nets, see below


class Estimator(BaseEstimator):
    """Antithetic sampling at the discount floor + a closed-form-prior control variate."""

    def setup(self, ctx: SetupContext) -> None:
        _ = ctx

    # ------------------------------------------------------------------ analytic pass
    def _gains(self, weights, width):
        """Covariance propagation. Kept for its per-layer gates Phi(alpha), not its mean."""
        mu = fnp.zeros(width)
        cov = fnp.eye(width)
        v_prev = None
        v_prev2 = None
        gains = []
        rows = []
        for w in weights:
            mu_pre = w.T @ mu
            cov_pre = fnp.einsum("ij,ia,jb->ab", cov, w, w)
            var_pre = fnp.maximum(fnp.diag(cov_pre), 1e-12)
            if v_prev is not None and v_prev2 is not None:
                var_pre = fnp.maximum(var_pre + _RECURRENCE_ALPHA * (v_prev - v_prev2), 1e-12)
            sigma_pre = fnp.sqrt(var_pre)
            alpha = mu_pre / sigma_pre
            Phi = flops.stats.norm.cdf(alpha)
            phi = flops.stats.norm.pdf(alpha)
            mu = mu_pre * Phi + sigma_pre * phi
            ez2 = (mu_pre * mu_pre + var_pre) * Phi + mu_pre * sigma_pre * phi
            var_post = fnp.maximum(ez2 - mu * mu, 0.0)
            cov = fnp.multiply(fnp.outer(Phi, Phi), cov_pre)
            fnp.fill_diagonal(cov, var_post)
            v_prev2, v_prev = v_prev, var_post
            gains.append(Phi)
            rows.append(mu)
        return mu, gains, rows

    def _jacobian(self, weights, gains, width):
        """C = prod_{l>=2} W_l diag(Phi_l). Closed form -- no samples, no estimation noise."""
        C = fnp.eye(width)
        for layer in range(1, len(weights)):
            C = C @ (weights[layer] * gains[layer][None, :])
        return C

    # ------------------------------------------------------------------ the estimate
    def predict(self, mlp: MLP, budget: int) -> fnp.ndarray:
        width, depth = mlp.width, mlp.depth
        weights = mlp.weights

        mu_analytic, gains, analytic_rows = self._gains(weights, width)
        C_prior = self._jacobian(weights, gains, width)

        # how many samples fit under the discount floor, after the setup above is paid for
        setup = 4.0 * depth * width ** 3 + 2.0 * (depth - 1) * width ** 3
        per_sample = 2.0 * depth * width ** 2 + 4.0 * (width + 1) ** 2 + 4.0 * (width + 1) * width
        n = int((_FLOOR_FRACTION * budget * _SAFETY - setup) / per_sample)

        # Per-sample cost falls as width^2, so on a narrow network the same budget buys an
        # absurd number of rows -- at width 4 the floor pays for ~1e8 samples, which is a
        # memory failure, not an accuracy gain. The competition shape is fixed at 256x32, but
        # `whest validate` exercises a (2,4) toy and a submission that dies there is a
        # submission that never runs.
        n = min(n, _MAX_ROWS // width)
        n = n // 2 * 2                               # even, so antithetic pairs are exact

        # A budget too small to sample meaningfully is not this estimator's regime -- the
        # local engine defaults to 4e9, 68x under the competition's 2.72e11, and 10% of that
        # does not even cover the setup. Fall back to the analytic mean rather than returning
        # a handful of samples, which would be far worse than either.
        if n < _MIN_SAMPLES:
            return fnp.stack(analytic_rows, axis=0)

        rng = fnp.random.default_rng(mlp.seed)
        half = rng.standard_normal((n // 2, width))
        X = fnp.concatenate([half, -half], axis=0)   # odd functions now average to exactly 0

        # forward pass, recording every layer mean; keep layer 1 for the control variate
        rows = []
        act = X
        v1 = None
        for i, w in enumerate(weights):
            pre = act @ w
            if i == 0:
                v1 = pre
            act = fnp.maximum(pre, 0.0)
            rows.append(fnp.mean(act, axis=0))
        final = act

        # even, exactly-zero-mean, ratioed by its own known scale so every column matches
        sigma = fnp.sqrt(fnp.sum(weights[0] * weights[0], axis=0))
        u = v1 / sigma
        B = fnp.abs(u) - fnp.sqrt(fnp.array(2.0 / 3.141592653589793))
        # C_prior acts on |v| = sigma * |u|, and ReLU(v) = (v + |v|)/2 halves it
        prior = 0.5 * (sigma[:, None] * C_prior)

        rows[-1] = self._corrected(B, final, prior, n)
        rows[-1] = _BLEND_W * mu_analytic + (1.0 - _BLEND_W) * rows[-1]
        return fnp.stack(rows, axis=0)

    def _corrected(self, B, f, prior, n):
        """Two-fold cross-fit: no sample is corrected by a coefficient that saw it.

        Folds are cut on the antithetic PAIR id, never between partners, so each fold keeps
        the exact-zero-mean property that makes odd columns vanish.
        """
        pair = fnp.arange(n) % (n // 2)
        est = fnp.zeros(f.shape[1])
        for j in range(2):
            te = pair % 2 == j
            tr = ~te
            Bt = B[tr]
            ft = f[tr]
            Bc = Bt - fnp.mean(Bt, axis=0)
            fc = ft - fnp.mean(ft, axis=0)
            m = Bt.shape[0]
            S = Bc.T @ Bc / m
            G = Bc.T @ fc / m
            scale = fnp.trace(S) / S.shape[0]
            ridge = _RIDGE_TAU * scale
            C = fnp.linalg.solve(S + ridge * fnp.eye(S.shape[0]), G + ridge * prior)
            est = est + (fnp.mean(f[te], axis=0) - fnp.mean(B[te], axis=0) @ C) / 2.0
        return est


if __name__ == "__main__":
    import argparse
    import importlib.util
    import sys
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Iterate on your estimator locally.")
    parser.add_argument("--baseline", default=None)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--depth", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from local_engine import build_mlp, compare_against_monte_carlo

    mlp = build_mlp(width=args.width, depth=args.depth, seed=args.seed)
    print("--- Your estimator ---")
    compare_against_monte_carlo(Estimator(), mlp)

    if args.baseline:
        d = Path(__file__).resolve().parent / "examples"
        cand = [d / f"{args.baseline}.py", *d.glob(f"??_{args.baseline}.py")]
        path = next(p for p in cand if p.is_file())
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        print(f"\n--- Baseline: {args.baseline} ---")
        compare_against_monte_carlo(mod.Estimator(), mlp)

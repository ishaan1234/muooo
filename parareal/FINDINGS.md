# Parallel-in-time (Parareal) training: go/no-go results from the NQM sandbox

## Prior work (verified from the PDFs)
- Schroder 2017, arXiv:1708.02276. MGRIT over training steps; tiny 3-4 layer nets, full-batch GD. "First successful application of parallel-in-time to NN training" is already claimed there.
- Araújo, Krzysik, De Sterck 2026, arXiv:2603.20879 / ETNA vol. 66. MGRIT over GD on convex quadratic and elastic-obstacle problems; speedup only estimated. Sec. 8: MGRIT fails to converge with Nesterov momentum unless beta ≈ 0, which they attribute to hyperbolic (wave-like) dynamics.

## Exp 1: Parareal convergence on the NQM (exp1_convergence.py)
d=64, kappa=1e4, S=16 slices, W=64 steps. "K" is the number of iterations (out of 16) until the max slice loss error falls below the tolerance.
- Velocity extrapolation (G Jacobian = I; the plan's G and the "staggered DiLoCo" link) diverges: loss errors reach 1e5–1e8 at k=1..4, for SGD, momentum and Adam alike. Cause: G's Jacobian is ≈ 1 on sharp modes where the fine solver's is ≈ 0, so errors grow combinatorially.
- Feasible G variants (Picard, scalar-damped, truncated short run, diagonal secant) need K ≈ 9–14 of 16. That gives no speedup.
- Oracle G (exact Jacobian of W steps) needs K=1. With additive noise, F is affine, so noise does not slow convergence; only the Jacobian mismatch does. The oracle costs as much as the fine solve.

## Exp 2: serial rounds to target vs parallel workers P (exp2_wall.py, exp2b_rot.py)
d=400, kappa=1e3, B0=10, target = 2e-3·L0. Batch-scaling numbers use the exact closed-form expected loss (closed_form.py, validated against simulation).

| P | SGD batch scaling | heavy-ball batch scaling | Parareal, best feasible G (rotated basis) |
|---|---|---|---|
| 16 | 1038 | 949 | 10582 |
| 64 | 327 | 238 | 8194 |
| 256 | 154 | 70 | 5429 |
| 4096 | 96 | 46 | n/a |

The CG floor is 18 rounds. This is the optimum over the Krylov space and a lower bound for any method whose iterates are linear combinations of past iterates and gradients, which includes Parareal with SGD or momentum fine solvers and linear G.

Note: in the Hessian eigenbasis, the diagonal secant reaches K=2, but only because a per-coordinate secant is then the exact Jacobian. Under a random rotation, the realistic case, it needs K = 11–89.

## Conclusion
1. On quadratics, Parareal over optimizer steps cannot beat tuned large-batch momentum (Krylov argument). At most, the large-batch wall (46 rounds) sits within 2.6× of the information-theoretic floor (18 rounds).
2. In practice it is 10–80× *worse* than plain batch scaling at equal parallelism, because no cheap G reproduces the W-step Jacobian across the curvature spectrum.
3. Any win on LLMs would have to come from non-quadratic effects. Nothing in these results suggests such effects exist, and momentum (which AdamW uses) is the case where the 2026 MGRIT paper already reported failure.

"""Closed-form expected loss of SGD / heavy-ball on the diagonal NQM, vectorised over time grid."""
import numpy as np

TGRID = np.unique(np.round(np.geomspace(1, 3e6, 1500)).astype(np.int64))


def loss_curve(h, th0, B, lr, beta=0.0):
    """Expected loss at each t in TGRID. Heavy-ball m'=beta m+g, th'=th-lr m' (beta=0 -> SGD)."""
    d = len(h)
    A = np.zeros((d, 2, 2))
    A[:, 0, 0] = 1 - lr * h; A[:, 0, 1] = -lr * beta; A[:, 1, 0] = h; A[:, 1, 1] = beta
    lam, V = np.linalg.eig(A)  # (d,2), (d,2,2)
    if np.max(np.abs(lam)) >= 1:
        return np.full(len(TGRID), np.inf)
    Vi = np.linalg.inv(V)
    x0 = np.stack([th0, np.zeros(d)], -1).astype(complex)
    c = np.einsum("dij,dj->di", Vi, x0)  # coords in eigbasis
    # mean theta at t: sum_i V[0,i] lam_i^t c_i
    lt = lam[None, :, :] ** TGRID[:, None, None]  # (T,d,2)
    mean = np.einsum("di,tdi,di->td", V[:, 0, :], lt, c).real
    # covariance: C_t = sum_{s<t} A^s Q A^sT, Q = (h/B) b b^T, b = (-lr, 1)
    b = np.array([-lr, 1.0])
    bt = np.einsum("dij,j->di", Vi, b.astype(complex))  # Vi b
    # (A^s Q A^sT)_00 = (h/B) |sum_i V0i lam_i^s bt_i|^2  (real A -> conj pairs)
    # = (h/B) sum_{i,j} V0i bt_i conj(V0j bt_j) (lam_i conj(lam_j))^s
    w = V[:, 0, :] * bt  # (d,2)
    var = np.zeros((len(TGRID), d))
    for i in range(2):
        for j in range(2):
            r = lam[:, i] * np.conj(lam[:, j])  # (d,)
            geo = (1 - r[None] ** TGRID[:, None]) / (1 - r[None])
            var += ((w[:, i] * np.conj(w[:, j]))[None] * geo).real
    var *= (h / B)[None]
    return 0.5 * np.sum(h[None] * (mean**2 + var), axis=1)


def steps_to(h, th0, B, lr, beta, target):
    L = loss_curve(h, th0, B, lr, beta)
    idx = np.where(L <= target)[0]
    return int(TGRID[idx[0]]) if len(idx) else np.inf

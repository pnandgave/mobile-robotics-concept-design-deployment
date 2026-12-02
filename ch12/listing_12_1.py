import numpy as np

def best_fit(P, Q):
    """Closed-form rotation and translation taking P onto Q."""
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    cross = np.sum(Pc[:, 0] * Qc[:, 1] - Pc[:, 1] * Qc[:, 0])
    dot = np.sum(Pc[:, 0] * Qc[:, 0] + Pc[:, 1] * Qc[:, 1])
    th = np.arctan2(cross, dot)
    R = np.array([[np.cos(th), -np.sin(th)],
                  [np.sin(th), np.cos(th)]])
    return R, mq - R @ mp

def icp(src, dst, iters=50, reject=0.5, tol=1e-6):
    """Align point set src (N x 2) to dst (M x 2)."""
    R, t = np.eye(2), np.zeros(2)
    for _ in range(iters):
        S = src @ R.T + t
        d2 = ((S[:, None, :] - dst[None, :, :]) ** 2).sum(-1)
        j = d2.argmin(1)                       # nearest neighbour
        ok = np.sqrt(d2[np.arange(len(S)), j]) < reject
        dR, dt = best_fit(S[ok], dst[j[ok]])
        R, t = dR @ R, dR @ t + dt             # compose increment
        if np.linalg.norm(dt) < tol and abs(dR[1, 0]) < tol:
            break
    return R, t

# 40 scattered reflections (rack uprights, pillars) in a 6 m x 4 m patch
rng = np.random.default_rng(1)
dst = rng.uniform([0, 0], [6, 4], (40, 2))
th = np.radians(6.0)                           # true motion
Rt = np.array([[np.cos(th), -np.sin(th)],
               [np.sin(th), np.cos(th)]])
src = (dst - [0.20, 0.10]) @ Rt                # same points, seen
src += rng.normal(0, 0.01, src.shape)          # after the move
R, t = icp(src, dst)
print(np.round(np.degrees(np.arctan2(R[1, 0], R[0, 0])), 2),
      np.round(t, 3))
# prints: 6.01 [0.201 0.101]

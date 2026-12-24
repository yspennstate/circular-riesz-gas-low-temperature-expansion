"""First low-temperature coefficient of the circular Riesz gas: formula against direct integration."""
import numpy as np
from numpy.polynomial.legendre import leggauss

def coefficient(N, s, K=None):
    """c_{1,N} and Q_N from the covariances C_kl(h); lengths k = aN+b grouped by residue b."""
    al = s * (s + 1)
    th = 2 * np.pi * np.arange(1, N) / N
    # exact length sums on the ring: w_k W_k with k=aN+b equals (b/k) times the b-average
    b = np.arange(1, N)
    a = np.arange(0, 1500)[:, None]
    k = a * N + b
    A_end = 1500 * N
    def lensum(p):                                        # sum over k=b mod N of 2 k^-s (b/k)^p, with integral tail
        t = 2 * b.astype(float) ** p * np.sum(k.astype(float) ** (-s - p), axis=0)
        return t + 2 * b.astype(float) ** p * (A_end + b - N / 2.) ** (1 - s - p) / (N * (s + p - 1))
    w2, w3, w4 = lensum(2), lensum(3), lensum(4)
    mult = np.array([np.sin(bb * th / 2) / (bb * np.sin(th / 2)) * np.exp(1j * (bb - 1) * th / 2) for bb in b])
    sym = al * (w2[:, None] * np.abs(mult) ** 2).sum(0)
    h = np.arange(N)
    ph = np.exp(1j * np.outer(th, h))
    Ckk = (np.abs(mult) ** 2 / sym).sum(1) / N
    Q = (w4 * Ckk ** 2).sum()
    cub = 0.
    for i in range(len(b)):
        C = ((mult[i] * mult.conj() / sym) @ ph).real / N
        cub += w3[i] * (w3 * (C ** 3).sum(1)).sum()
    c1 = (al * (s + 2)) ** 2 / 12 * cub - al * (s + 2) * (s + 3) / 8 * Q
    detpin = np.prod(sym * 2 * (1 - np.cos(th))) / N
    return c1, Q, detpin, (-al*(s+2)*(s+3)*Q/8, -al*(s+2)*(s+5)*Q/24)

def energy(g, s, K=12):
    """E_N for gaps g (last axis of length N), images summed with an Euler-Maclaurin tail."""
    N = g.shape[-1]
    E = np.zeros(g.shape[:-1])
    for i in range(N):
        S = np.zeros(g.shape[:-1])
        for b in range(1, N):
            S = S + g[..., (i + b - 1) % N]
            for a in range(K):
                E += 2 * ((S + a * N) ** (-s) - (b + a * N) ** (-s))
            f = lambda x: x ** (1 - s) / (s - 1) / N + x ** (-s) / 2 + s * N * x ** (-s - 1) / 12 - s * (s+1) * (s+2) * N**3 * x ** (-s - 3) / 720
            E += 2 * (f(S + K * N) - f(b + K * N))
    return E

def pressure(N, s, betas, n=160):
    x, w = leggauss(n)
    if N == 2:
        u = 1 + x; g = np.stack([u, 2 - u], -1); W = w
    else:                                                 # N = 3, Duffy map of the simplex
        u = (x + 1) / 2; wu = w / 2
        A, B = np.meshgrid(u, u, indexing='ij')
        g1 = 3 * A; g2 = 3 * (1 - A) * B
        g = np.stack([g1, g2, 3 - g1 - g2], -1); W = 9 * (1 - A) * np.outer(wu, wu)
    E = energy(g, s)
    return [np.log(np.sum(W * np.exp(-b * E))) / N for b in betas]

for s in (.3, .5, .8):
    for N in (2, 3):
        c1, Q, dp, br = coefficient(N, s)
        betas = np.array([20., 40., 80., 160.])
        P = np.array(pressure(N, s, betas))
        r = P - (N - 1) / (2 * N) * np.log(2 * np.pi / betas) + np.log(dp) / (2 * N)
        v = r * betas
        print('s', s, 'N', N, 'formula %.7f' % c1, 'integral beta*r:', np.round(v, 6), 'extrapolated %.6f' % (2 * v[3] - v[2]), flush=True)
for s in (.3, .5, .8):
    print('s', s, [(N, round(coefficient(N, s)[0], 6)) for N in (10, 20, 40, 80)], 'bounds at N=160', np.round(coefficient(160, s)[3], 5), flush=True)

"""Data for the figures of the circular Riesz gas paper (formulas (1.7), (1.8), (3.1) and the symbol b)."""
import numpy as np
from scipy.special import zeta, gamma

def coefficient(N, s):
    """c_{1,N} and Q_N from the covariances C_kl(h); lengths k = aN+b grouped by residue b (as in first_coefficient.py)."""
    al = s * (s + 1)
    th = 2 * np.pi * np.arange(1, N) / N
    b = np.arange(1, N)
    a = np.arange(0, 1500)[:, None]
    k = a * N + b
    A_end = 1500 * N
    def lensum(p):
        t = 2 * b.astype(float) ** p * np.sum(k.astype(float) ** (-s - p), axis=0)
        return t + 2 * b.astype(float) ** p * (A_end + b - N / 2.) ** (1 - s - p) / (N * (s + p - 1))
    w2, w3, w4 = lensum(2), lensum(3), lensum(4)
    mult = np.array([np.sin(bb * th / 2) / (bb * np.sin(th / 2)) * np.exp(1j * (bb - 1) * th / 2) for bb in b])
    sym = al * (w2[:, None] * np.abs(mult) ** 2).sum(0)
    h = np.arange(N)
    ph = np.exp(1j * np.outer(th, h))
    Q = (w4 * ((np.abs(mult) ** 2 / sym).sum(1) / N) ** 2).sum()
    cub = 0.
    for i in range(len(b)):
        C = ((mult[i] * mult.conj() / sym) @ ph).real / N
        cub += w3[i] * (w3 * (C ** 3).sum(1)).sum()
    c1 = (al * (s + 2)) ** 2 / 12 * cub - al * (s + 2) * (s + 3) / 8 * Q
    return float(c1), float(Q), float(-al*(s+2)*(s+3)*Q/8), float(-al*(s+2)*(s+5)*Q/24)

def Lsym(theta, s, K=40):
    """L(theta) = sum (1-cos k theta) k^(-s-2), 0 < theta <= pi, by the expansion of the polylogarithm."""
    sg = s + 2
    out = -gamma(1 - sg) * np.cos(np.pi * (sg - 1) / 2) * theta ** (sg - 1)
    fact = 1.0
    for m in range(1, K + 1):
        fact *= (2 * m - 1) * (2 * m)
        out = out - zeta(sg - 2 * m) * (-1) ** m * theta ** (2 * m) / fact
    return out

def bsym(theta, s):
    al = s * (s + 1)
    return (1 - np.cos(theta)) / (2 * al * Lsym(theta, s))

S = (0.3, 0.5, 0.8)
# control of the series against the direct sum
for s in S:
    k = np.arange(1, 4000001, dtype=float)
    for th in (0.3, 2.0, np.pi):
        direct = np.sum((1 - np.cos(k * th)) * k ** (-s - 2)) + (4000000.5) ** (-s - 1) / (s + 1)
        print('check L', s, round(float(th), 3), '%.9f %.9f' % (Lsym(th, s), direct), flush=True)

# symbol
th = np.linspace(0, np.pi, 241)[1:]
np.savetxt('symbol.dat', np.column_stack([np.r_[0, th]] + [np.r_[0, bsym(th, s)] for s in S]), header='theta b03 b05 b08', comments='', fmt='%.6g')

# kernel on the ring of M sites
M = 2 ** 18
tj = 2 * np.pi * np.arange(1, M // 2 + 1) / M
jj = np.unique(np.round(np.logspace(0, 3, 40)).astype(int))
ll = np.unique(np.round(np.logspace(0, 3, 31)).astype(int))
kern, avg = [jj], [ll]
for s in S:
    half = bsym(tj, s)
    spec = np.r_[0.0, half, half[:-1][::-1]]
    bh = np.fft.ifft(spec).real
    kern.append(np.abs(bh[jj]))
    theta_full = 2 * np.pi * np.arange(M) / M
    norms = []
    for l in ll:
        u = np.zeros(M); u[:l] = 1.0 / l
        norms.append(np.abs(np.fft.ifft(spec * np.fft.fft(u)).real).sum())
    avg.append(np.array(norms))
    print('kernel', s, 'sign of hat b_j, j=1..5', np.sign(bh[1:6]), 'sum', bh.sum(), flush=True)
np.savetxt('kernel.dat', np.column_stack(kern), header='j b03 b05 b08', comments='', fmt='%.6g')
np.savetxt('avgnorm.dat', np.column_stack(avg), header='l b03 b05 b08', comments='', fmt='%.6g')
for i, s in enumerate(S):
    y = avg[i + 1]
    print('slope of norm between l=100 and 1000', s, float(np.log(y[-1] / y[-11]) / np.log(ll[-1] / ll[-11])), 'expected', s - 1)
    y = kern[i + 1]
    print('slope of kernel', s, float(np.log(y[-1] / y[-14]) / np.log(jj[-1] / jj[-14])), 'expected', s - 2)

# first coefficient as a function of s
ss = np.round(np.r_[0.1, np.arange(0.15, 0.951, 0.05)], 3)
rows = []
for s in ss:
    c3, q3, lo3, hi3 = coefficient(3, float(s))
    c80 = coefficient(80, float(s))[0]
    c160, q, lo, hi = coefficient(160, float(s))
    rows.append([s, c3, c80, c160, lo, hi])
    print('c1', s, c3, c80, c160, lo, hi, flush=True)
np.savetxt('c1.dat', np.array(rows), header='s c3 c80 c160 lower upper', comments='', fmt='%.7g')
print('done')

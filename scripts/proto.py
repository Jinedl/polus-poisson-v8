import sys
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

A1, B1, A2, B2 = -1.0, 1.0, -1.0, 1.0

def v0(x, y):
    return np.sin(x + y)

def overlap(lo, hi, a, b):
    return np.maximum(0.0, np.minimum(hi, b) - np.maximum(lo, a))

def fractions(M, N):
    h1, h2 = (B1 - A1) / M, (B2 - A2) / N
    x = A1 + h1 * np.arange(M + 1)
    y = A2 + h2 * np.arange(N + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    fx = overlap(X - 0.5 * h1, X + 0.5 * h1, 0.0, 1.0) / h1
    fy = overlap(Y - 0.5 * h2, Y + 0.5 * h2, 0.0, 1.0) / h2
    fx = np.where(fx > 1 - 1e-12, 1.0, np.where(fx < 1e-12, 0.0, fx))
    fy = np.where(fy > 1 - 1e-12, 1.0, np.where(fy < 1e-12, 0.0, fy))
    return h1, h2, X, Y, fx * fy

def build(M, N):
    h1, h2, X, Y, fhat = fractions(M, N)
    h = max(h1, h2)
    eps2 = h ** 4
    Q = fhat / eps2
    F = 1.0 - fhat
    ni, nj = M - 1, N - 1
    idx = lambda i, j: (i - 1) * nj + (j - 1)
    B = np.zeros(ni * nj)
    rows, cols, vals = [], [], []
    for i in range(1, M):
        for j in range(1, N):
            k = idx(i, j)
            d = 2 / h1**2 + 2 / h2**2 + Q[i, j]
            rows.append(k); cols.append(k); vals.append(d)
            b = F[i, j] + Q[i, j] * v0(X[i, j], Y[i, j])
            for di, dj, c in ((-1, 0, 1 / h1**2), (1, 0, 1 / h1**2), (0, -1, 1 / h2**2), (0, 1, 1 / h2**2)):
                ii, jj = i + di, j + dj
                if 1 <= ii <= M - 1 and 1 <= jj <= N - 1:
                    rows.append(k); cols.append(idx(ii, jj)); vals.append(-c)
                else:
                    b += c * v0(X[ii, jj], Y[ii, jj])
            B[k] = b
    A = sp.csr_matrix((vals, (rows, cols)), shape=(ni * nj, ni * nj))
    return A, B, (h1, h2, X, Y, Q)

def pcg(A, B, D, h1h2, delta, maxit=None):
    n = len(B)
    maxit = maxit or n
    w = np.zeros(n)
    r = B.copy()
    z = r / D
    p = z.copy()
    zr = z @ r
    Jprev = 0.0
    viol = 0
    for k in range(1, maxit + 1):
        Ap = A @ p
        alpha = zr / (Ap @ p)
        w += alpha * p
        r -= alpha * Ap
        J = -0.5 * h1h2 * ((B + r) @ w)
        if J > Jprev + 1e-15:
            viol += 1
        Jprev = J
        if abs(alpha) * np.sqrt(h1h2 * (p @ p)) < delta:
            return w, k, viol
        z = r / D
        zr_new = z @ r
        p = z + (zr_new / zr) * p
        zr = zr_new
    return w, maxit, viol

def full_from_unknowns(w, M, N, X, Y):
    W = v0(X, Y).copy()
    W[1:M, 1:N] = w.reshape(M - 1, N - 1)
    return W

def direct_L(M, N):
    h1, h2 = (B1 - A1) / M, (B2 - A2) / N
    x = A1 + h1 * np.arange(M + 1)
    y = A2 + h2 * np.arange(N + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    tol = 1e-9

    inside = np.zeros((M + 1, N + 1), bool)
    for i in range(1, M):
        for j in range(1, N):
            inside[i, j] = not (X[i, j] > -tol and Y[i, j] > -tol)

    ids = -np.ones((M + 1, N + 1), int)
    ids[inside] = np.arange(inside.sum())
    n = inside.sum()
    A = sp.lil_matrix((n, n))
    b = np.ones(n)
    for i in range(1, M):
        for j in range(1, N):
            if not inside[i, j]:
                continue
            k = ids[i, j]
            A[k, k] = 2 / h1**2 + 2 / h2**2
            for di, dj, c in ((-1, 0, 1 / h1**2), (1, 0, 1 / h1**2), (0, -1, 1 / h2**2), (0, 1, 1 / h2**2)):
                ii, jj = i + di, j + dj
                if inside[ii, jj]:
                    A[k, ids[ii, jj]] = -c
                else:
                    b[k] += c * v0(X[ii, jj], Y[ii, jj])
    sol = spla.spsolve(A.tocsr(), b)
    W = np.full((M + 1, N + 1), np.nan)
    W[inside] = sol
    return W, inside, X, Y

if __name__ == "__main__":
    for M in (20, 40, 80):
        N = M
        A, B, (h1, h2, X, Y, Q) = build(M, N)
        Dg = A.diagonal()
        wd = spla.spsolve(A.tocsc(), B)
        Wd = full_from_unknowns(wd, M, N, X, Y)
        WL, inside, _, _ = direct_L(M, N)
        domain = inside
        print(f"--- M=N={M}, Q max = {Q.max():.3e}")
        err_fd = np.nanmax(np.abs(Wd[domain] - WL[domain]))
        print(f"max|w_fict - w_directL| on D nodes = {err_fd:.3e}")
        for delta in (1e-6, 1e-8, 1e-10):
            w, it, viol = pcg(A, B, Dg, h1 * h2, delta)
            print(f"delta={delta:.0e}: iters={it:4d}  max|w_pcg-w_direct|={np.abs(w-wd).max():.2e}  J-violations={viol}")

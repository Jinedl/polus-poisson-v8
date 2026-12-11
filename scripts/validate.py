import struct
import sys
import numpy as np
import scipy.sparse.linalg as spla

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import proto

def load(path):
    with open(path, "rb") as f:
        M, N = struct.unpack("ii", f.read(8))
        W = np.fromfile(f, dtype=np.float64).reshape(M + 1, N + 1)
    return W

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "cmp":
        a, b = load(sys.argv[2]), load(sys.argv[3])
        print(f"max|diff| = {np.abs(a - b).max():.3e}")
    elif mode == "seq":
        rows = []
        for M in (20, 40, 80):
            W = load(f"out/seq_{M}.bin")
            A, B, (h1, h2, X, Y, Q) = proto.build(M, M)
            wd = spla.spsolve(A.tocsc(), B)
            Wd = proto.full_from_unknowns(wd, M, M, X, Y)
            WL, inside, _, _ = proto.direct_L(M, M)
            e_lin = np.abs(W - Wd).max()
            e_L = np.nanmax(np.abs(W[inside] - WL[inside]))

            rows.append((M, e_lin, e_L))
            print(f"M=N={M}: max|w_CG - w_direct(SLAE)| = {e_lin:.3e}; max|w_fict - w_directL| on D = {e_L:.3e}")

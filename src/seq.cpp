#include <chrono>

#include "common.h"

using namespace prob;

static double now() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    Options opt = parse_args(argc, argv);
    Params P;
    P.init(opt.M, opt.N);
    const int M = P.M, N = P.N, ld = N + 1;
    const size_t sz = (size_t)(M + 1) * (N + 1);

    std::vector<double> w(sz, 0.0), r(sz, 0.0), p(sz, 0.0), Ap(sz, 0.0), Dg(sz, 1.0), iD(sz, 1.0), B(sz, 0.0);

    double t0 = now();
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            NodeCoef c = node_coef(P, i, j);
            size_t k = (size_t)i * ld + j;
            Dg[k] = c.D;
            iD[k] = 1.0 / c.D;
            B[k] = c.B;
        }
    double t_setup = now() - t0;

    double zr = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = (size_t)i * ld + j;
            r[k] = B[k];
            p[k] = r[k] * iD[k];
            zr += r[k] * p[k];
        }

    const long maxit = (long)(M - 1) * (N - 1);
    long it = 0;
    double dnorm = 0.0, Jprev = 0.0;
    long Jviol = 0;

    t0 = now();
    while (it < maxit) {
        ++it;

        double pAp = 0.0, pp = 0.0;
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = (size_t)i * ld + j;
                double ap = Dg[k] * p[k] - (p[k - ld] + p[k + ld]) * P.ih1sq - (p[k - 1] + p[k + 1]) * P.ih2sq;
                Ap[k] = ap;
                pAp += ap * p[k];
                pp += p[k] * p[k];
            }
        double alpha = zr / pAp;
        dnorm = std::fabs(alpha) * std::sqrt(P.hh * pp);

        double zrNew = 0.0;
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = (size_t)i * ld + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                zrNew += r[k] * r[k] * iD[k];
            }
        if (opt.checkJ) {
            double s = 0.0;
            for (int i = 1; i < M; ++i)
                for (int j = 1; j < N; ++j) {
                    size_t k = (size_t)i * ld + j;
                    s += (B[k] + r[k]) * w[k];
                }
            double J = -0.5 * P.hh * s;
            if (it > 1 && J > Jprev + 1e-12 * std::fabs(Jprev)) ++Jviol;
            Jprev = J;
        }
        if (dnorm < opt.delta) break;

        double beta = zrNew / zr;
        zr = zrNew;
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = (size_t)i * ld + j;
                p[k] = r[k] * iD[k] + beta * p[k];
            }
    }
    double t_solve = now() - t0;

    double rr = 0.0, Bw = 0.0, rw = 0.0;
    for (int i = 1; i < M; ++i)
        for (int j = 1; j < N; ++j) {
            size_t k = (size_t)i * ld + j;
            rr += r[k] * r[k];
            Bw += B[k] * w[k];
            rw += r[k] * w[k];
        }
    double rnorm = std::sqrt(P.hh * rr), J = -0.5 * P.hh * (Bw + rw);

    std::printf("RESULT code=seq M=%d N=%d procs=1 threads=1 iters=%ld time=%.6f setup=%.6f delta=%.1e dnorm=%.3e rnorm=%.3e J=%.10e Jviol=%ld\n",
                M, N, it, t_solve, t_setup, opt.delta, dnorm, rnorm, J, Jviol);

    if (!opt.out.empty()) {
        std::vector<double> W(sz);
        for (int i = 0; i <= M; ++i)
            for (int j = 0; j <= N; ++j) {
                bool bnd = (i == 0 || i == M || j == 0 || j == N);
                W[(size_t)i * ld + j] = bnd ? v0(P.x(i), P.y(j)) : w[(size_t)i * ld + j];
            }
        write_solution(opt.out.c_str(), P, W);
    }
    return 0;
}

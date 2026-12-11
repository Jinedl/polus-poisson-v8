#include <chrono>

#include "common.h"
#include <chrono>

using namespace prob;

static double now() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double>(clk::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    const auto wall = [] { return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double started = wall();
    double ap_time=0, wr_time=0, dir_time=0, halo_time=0, coll_time=0;
    Options opt = parse_args(argc, argv);
    if (opt.M<3 || opt.N<3 || opt.delta<=0 || opt.steps<0) {
        std::fprintf(stderr,"invalid grid or solver parameters\n");

        return 2;
    }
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

    const long dimension = (long)(M - 1) * (N - 1);
    const long maxit = opt.steps > 0 ? std::min(dimension, opt.steps) : dimension;
    long it = 0;
    double dnorm = 0.0, Jprev = 0.0;
    long Jviol = 0;

    t0 = now();
    const double init_time=wall()-started;
    while (it < maxit) {
        ++it;
        double phase=wall();

        double pAp = 0.0, pp = 0.0;
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = (size_t)i * ld + j;
                double ap = Dg[k] * p[k] - (p[k - ld] + p[k + ld]) * P.ih1sq - (p[k - 1] + p[k + 1]) * P.ih2sq;
                Ap[k] = ap;
                pAp += ap * p[k];
                pp += p[k] * p[k];
            }
        ap_time+=wall()-phase;
        double alpha = zr / pAp;
        dnorm = std::fabs(alpha) * std::sqrt(P.hh * pp);

        phase=wall();
        double zrNew = 0.0;
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = (size_t)i * ld + j;
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                zrNew += r[k] * r[k] * iD[k];
            }
        wr_time+=wall()-phase;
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
        phase=wall();
        for (int i = 1; i < M; ++i)
            for (int j = 1; j < N; ++j) {
                size_t k = (size_t)i * ld + j;
                p[k] = r[k] * iD[k] + beta * p[k];
            }
        dir_time+=wall()-phase;
    }
    double t_solve = now() - t0;
    const double finishing=wall();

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
    for (auto* vec:{&w,&r,&p,&Ap,&Dg,&iD,&B}) std::vector<double>().swap(*vec);
    double fields[]={init_time,ap_time,wr_time,dir_time,halo_time,coll_time,wall()-finishing,t_solve,wall()-started};
    const double* worst=fields;
    const double finalize=0.;
    {
        const char* names[]={"init","ap","wr","p","halo","collective","finish","solve","total"};
        std::printf("PROFILE start=0 gpu_reduce=0 d2h=0 h2d=0");
        for (int k=0;k<9;++k) std::printf(" %s=%.9f",names[k],worst[k]);
        std::printf(" finalize_rank0=%.9f\n",finalize);
    }
    return dnorm<opt.delta||opt.steps>0?0:7;
}

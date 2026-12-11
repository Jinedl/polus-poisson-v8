#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "common.h"
#include <chrono>

using namespace prob;

static void split_range(int n, int parts, int idx, int& lo, int& hi) {
    int q = n / parts, rem = n % parts;
    lo = idx * q + std::min(idx, rem);
    hi = lo + q + (idx < rem ? 1 : 0);
}

static void choose_dims(int P, int M, int N, int& px, int& py, double& score) {
    px = 1; py = P; score = -1.0;
    for (int a = 1; a <= P; ++a) {
        if (P % a) continue;
        int b = P / a;
        if (a > M || b > N) continue;
        double nxmax = std::ceil((double)M / a), nxmin = std::floor((double)M / a);
        double nymax = std::ceil((double)N / b), nymin = std::floor((double)N / b);
        double s = std::min(nxmin / nymax, nymin / nxmax);
        if (s > score + 1e-12) { score = s; px = a; py = b; }
    }
}

int main(int argc, char** argv) {
    const auto wall = [] { return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double started = wall();
    double ap_time=0, wr_time=0, dir_time=0, halo_time=0, coll_time=0;
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, nprocs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    Options opt = parse_args(argc, argv);
#ifdef _OPENMP
    if (opt.threads > 0) omp_set_num_threads(opt.threads);
    const int nthreads = omp_get_max_threads();
    const char* code = "hybrid";
#else
    const int nthreads = 1;
    const char* code = "mpi";
#endif
    if (opt.M<3 || opt.N<3 || opt.delta<=0 || opt.steps<0) {
        std::fprintf(stderr,"invalid grid or solver parameters\n");
        MPI_Abort(MPI_COMM_WORLD,2);
        return 2;
    }
    Params P;
    P.init(opt.M, opt.N);
    const int M = P.M, N = P.N;

    int px, py;
    double score;
    choose_dims(nprocs, M, N, px, py, score);
    int dims[2] = {px, py}, periods[2] = {0, 0};
    MPI_Comm cart;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart);
    int coords[2];
    MPI_Cart_coords(cart, rank, 2, coords);
    int xlo, xhi, ylo, yhi;
    split_range(M, px, coords[0], xlo, xhi);
    split_range(N, py, coords[1], ylo, yhi);
    const int nx = xhi - xlo, ny = yhi - ylo;
    const int lny = ny + 2;
    const size_t lsz = (size_t)(nx + 2) * lny;

    int left, right, down, up;
    MPI_Cart_shift(cart, 0, 1, &left, &right);
    MPI_Cart_shift(cart, 1, 1, &down, &up);

    {
        int mn[2] = {nx, ny};
        int gmin[2], gmax[2];
        MPI_Allreduce(mn, gmin, 2, MPI_INT, MPI_MIN, cart);
        MPI_Allreduce(mn, gmax, 2, MPI_INT, MPI_MAX, cart);
        double rmin, rmax;
        {
            double a = (double)nx / ny;
            MPI_Allreduce(&a, &rmin, 1, MPI_DOUBLE, MPI_MIN, cart);
            MPI_Allreduce(&a, &rmax, 1, MPI_DOUBLE, MPI_MAX, cart);
        }
        if (rank == 0) {
            bool ok_diff = (gmax[0] - gmin[0] <= 1) && (gmax[1] - gmin[1] <= 1);
            bool ok_ratio = (rmin >= 0.5 - 1e-12) && (rmax <= 2.0 + 1e-12);
            std::printf("DECOMP procs=%d Px=%d Py=%d nx=[%d,%d] ny=[%d,%d] ratio=[%.3f,%.3f] diff_ok=%d ratio_ok=%d\n",
                        nprocs, px, py, gmin[0], gmax[0], gmin[1], gmax[1], rmin, rmax, (int)ok_diff, (int)ok_ratio);
        }
    }

    std::vector<double> w(lsz, 0.0), r(lsz, 0.0), p(lsz, 0.0), Ap(lsz, 0.0), Dg(lsz, 1.0), iD(lsz, 1.0), B(lsz, 0.0);

    const int il0 = (xlo == 0) ? 2 : 1, il1 = nx;
    const int jl0 = (ylo == 0) ? 2 : 1, jl1 = ny;
    auto L = [&](int il, int jl) { return (size_t)il * lny + jl; };

    MPI_Datatype col_t;
    MPI_Type_vector(nx, 1, lny, MPI_DOUBLE, &col_t);
    MPI_Type_commit(&col_t);

    auto exchange = [&](std::vector<double>& a) {
        MPI_Sendrecv(&a[L(nx, 1)], ny, MPI_DOUBLE, right, 0, &a[L(0, 1)], ny, MPI_DOUBLE, left, 0, cart,
                     MPI_STATUS_IGNORE);
        MPI_Sendrecv(&a[L(1, 1)], ny, MPI_DOUBLE, left, 1, &a[L(nx + 1, 1)], ny, MPI_DOUBLE, right, 1, cart,
                     MPI_STATUS_IGNORE);

        MPI_Sendrecv(&a[L(1, ny)], 1, col_t, up, 2, &a[L(1, 0)], 1, col_t, down, 2, cart, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&a[L(1, 1)], 1, col_t, down, 3, &a[L(1, ny + 1)], 1, col_t, up, 3, cart, MPI_STATUS_IGNORE);
    };

    MPI_Barrier(cart);
    double t0 = MPI_Wtime();
#pragma omp parallel for schedule(static)
    for (int il = il0; il <= il1; ++il)
        for (int jl = jl0; jl <= jl1; ++jl) {
            NodeCoef c = node_coef(P, xlo + il - 1, ylo + jl - 1);
            size_t k = L(il, jl);
            Dg[k] = c.D;
            iD[k] = 1.0 / c.D;
            B[k] = c.B;
        }
    double t_setup = MPI_Wtime() - t0;

    double zr_loc = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : zr_loc)
    for (int il = il0; il <= il1; ++il)
        for (int jl = jl0; jl <= jl1; ++jl) {
            size_t k = L(il, jl);
            r[k] = B[k];
            p[k] = r[k] * iD[k];
            zr_loc += r[k] * p[k];
        }

    double zr, zr_send = zr_loc;
    MPI_Allreduce(&zr_send, &zr, 1, MPI_DOUBLE, MPI_SUM, cart);

    const long dimension = (long)(M - 1) * (N - 1);
    const long maxit = opt.steps > 0 ? std::min(dimension, opt.steps) : dimension;
    long it = 0;
    double dnorm = 0.0;

    MPI_Barrier(cart);
    t0 = MPI_Wtime();
    const double init_time=wall()-started;
    while (it < maxit) {
        ++it;
        double phase=wall();
        exchange(p);
        halo_time+=wall()-phase;
        phase=wall();
        double s_loc[2] = {0.0, 0.0};
        double pAp_l = 0.0, pp_l = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : pAp_l, pp_l)
        for (int il = il0; il <= il1; ++il)
            for (int jl = jl0; jl <= jl1; ++jl) {
                size_t k = L(il, jl);
                double ap = Dg[k] * p[k] - (p[k - lny] + p[k + lny]) * P.ih1sq - (p[k - 1] + p[k + 1]) * P.ih2sq;
                Ap[k] = ap;
                pAp_l += ap * p[k];
                pp_l += p[k] * p[k];
            }
        s_loc[0] = pAp_l; s_loc[1] = pp_l;
        double s[2];
        ap_time+=wall()-phase;
        phase=wall();
        MPI_Allreduce(s_loc, s, 2, MPI_DOUBLE, MPI_SUM, cart);
        coll_time+=wall()-phase;
        double alpha = zr / s[0];
        dnorm = std::fabs(alpha) * std::sqrt(P.hh * s[1]);

        phase=wall();
        double zrn_l = 0.0;
#pragma omp parallel for schedule(static) reduction(+ : zrn_l)
        for (int il = il0; il <= il1; ++il)
            for (int jl = jl0; jl <= jl1; ++jl) {
                size_t k = L(il, jl);
                w[k] += alpha * p[k];
                r[k] -= alpha * Ap[k];
                zrn_l += r[k] * r[k] * iD[k];
            }
        double zrNew, zrn_send = zrn_l;
        wr_time+=wall()-phase;
        phase=wall();
        MPI_Allreduce(&zrn_send, &zrNew, 1, MPI_DOUBLE, MPI_SUM, cart);
        coll_time+=wall()-phase;
        if (dnorm < opt.delta) break;

        double beta = zrNew / zr;
        zr = zrNew;
        phase=wall();
#pragma omp parallel for schedule(static)
        for (int il = il0; il <= il1; ++il)
            for (int jl = jl0; jl <= jl1; ++jl) {
                size_t k = L(il, jl);
                p[k] = r[k] * iD[k] + beta * p[k];
            }
        dir_time+=wall()-phase;
    }
    MPI_Barrier(cart);
    double t_solve = MPI_Wtime() - t0;
    const double finishing=wall();

    double rr_l = 0.0, bw_l = 0.0, rw_l = 0.0;
    for (int il = il0; il <= il1; ++il)
        for (int jl = jl0; jl <= jl1; ++jl) {
            size_t k = L(il, jl);
            rr_l += r[k] * r[k];
            bw_l += B[k] * w[k];
            rw_l += r[k] * w[k];
        }
    double loc[3] = {rr_l, bw_l, rw_l}, glob[3];
    MPI_Allreduce(loc, glob, 3, MPI_DOUBLE, MPI_SUM, cart);
    double rnorm = std::sqrt(P.hh * glob[0]), J = -0.5 * P.hh * (glob[1] + glob[2]);
    double t_setup_max;
    MPI_Reduce(&t_setup, &t_setup_max, 1, MPI_DOUBLE, MPI_MAX, 0, cart);

    if (rank == 0)
        std::printf("RESULT code=%s M=%d N=%d procs=%d threads=%d iters=%ld time=%.6f setup=%.6f delta=%.1e dnorm=%.3e rnorm=%.3e J=%.10e Jviol=0\n",
                    code, M, N, nprocs, nthreads, it, t_solve, t_setup_max, opt.delta, dnorm, rnorm, J);

    if (!opt.out.empty()) {
        std::vector<double> blk((size_t)nx * ny);
        for (int il = 1; il <= nx; ++il)
            for (int jl = 1; jl <= ny; ++jl) blk[(size_t)(il - 1) * ny + (jl - 1)] = w[L(il, jl)];
        if (rank == 0) {
            const int ld = N + 1;
            std::vector<double> W((size_t)(M + 1) * (N + 1), 0.0);
            auto place = [&](const std::vector<double>& b, int xl, int yl, int bx, int by) {
                for (int a = 0; a < bx; ++a)
                    for (int c = 0; c < by; ++c) W[(size_t)(xl + a) * ld + (yl + c)] = b[(size_t)a * by + c];
            };
            place(blk, xlo, ylo, nx, ny);
            for (int src = 1; src < nprocs; ++src) {
                int cc[2];
                MPI_Cart_coords(cart, src, 2, cc);
                int a0, a1, b0, b1;
                split_range(M, px, cc[0], a0, a1);
                split_range(N, py, cc[1], b0, b1);
                std::vector<double> b((size_t)(a1 - a0) * (b1 - b0));
                MPI_Recv(b.data(), (int)b.size(), MPI_DOUBLE, src, 99, cart, MPI_STATUS_IGNORE);
                place(b, a0, b0, a1 - a0, b1 - b0);
            }
            for (int i = 0; i <= M; ++i)
                for (int j = 0; j <= N; ++j)
                    if (i == 0 || i == M || j == 0 || j == N) W[(size_t)i * ld + j] = v0(P.x(i), P.y(j));
            write_solution(opt.out.c_str(), P, W);
        } else {
            MPI_Send(blk.data(), (int)blk.size(), MPI_DOUBLE, 0, 99, cart);
        }
    }

    for (auto* vec:{&w,&r,&p,&Ap,&Dg,&iD,&B}) std::vector<double>().swap(*vec);
    double fields[]={init_time,ap_time,wr_time,dir_time,halo_time,coll_time,wall()-finishing,t_solve,wall()-started};
    double worst[9];
    MPI_Reduce(fields,worst,9,MPI_DOUBLE,MPI_MAX,0,cart);
    MPI_Type_free(&col_t);
    MPI_Comm_free(&cart);
    const double before_finalize=wall();
    MPI_Finalize();
    const double finalize=wall()-before_finalize;
    if (rank==0) {
        const char* names[]={"init","ap","wr","p","halo","collective","finish","solve","total"};
        std::printf("PROFILE start=0 gpu_reduce=0 d2h=0 h2d=0");
        for (int k=0;k<9;++k) std::printf(" %s=%.9f",names[k],worst[k]);
        std::printf(" finalize_rank0=%.9f\n",finalize);
    }
    return dnorm<opt.delta||opt.steps>0?0:7;
}

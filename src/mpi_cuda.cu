#include <mpi.h>
#include <cuda_runtime.h>
#include <chrono>
#include <limits>
#include "common.h"

using namespace prob;
using Clock = std::chrono::steady_clock;
static double seconds() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
static void check(cudaError_t error, const char* call) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(error));
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
}
#define CUDA(call) check((call), #call)

struct Grid {
    int m, n, first, rows;
    double hx, hy, xx, yy, eps2;
    __device__ size_t idx(size_t q) const {
        return (q / (n - 1) + 1) * (n + 1) + q % (n - 1) + 1;
    }
    __device__ size_t count() const { return size_t(rows) * (n - 1); }
};
struct Vectors { double *w, *r, *p, *ap, *diag, *b; };
struct Sums { double a, b; };

__device__ double overlap_fraction(double x, double h) {
    const double f = (fmin(x + h / 2, 1.) - fmax(x - h / 2, 0.)) / h;
    return f < 1e-12 ? 0. : (f > 1. - 1e-12 ? 1. : f);
}
__device__ Sums warp_sum(Sums s) {
    for (int shift = 16; shift; shift /= 2) {
        s.a += __shfl_down_sync(0xffffffffu, s.a, shift);
        s.b += __shfl_down_sync(0xffffffffu, s.b, shift);
    }
    return s;
}
__global__ void final_sum(const Sums* partial, int count, Sums* result) {
    Sums s{0., 0.};
    for (int i = threadIdx.x; i < count; i += 32) {
        s.a += partial[i].a;
        s.b += partial[i].b;
    }
    s = warp_sum(s);
    if (threadIdx.x == 0) *result = s;
}

enum Stage { Initialize, Apply, Update, Direction, Diagnose };
template<Stage stage>
__global__ void sweep(Grid g, Vectors v, double factor, Sums* partial) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    Sums s{0., 0.};
    for (size_t q = thread; q < g.count(); q += gridDim.x * blockDim.x) {
        const size_t k = g.idx(q);
        const int ld = g.n + 1;
        if (stage == Initialize) {
            const int i = g.first + int(q / (g.n - 1)), j = int(q % (g.n - 1)) + 1;
            const double x = -1. + i * g.hx, y = -1. + j * g.hy;
            const double fraction = overlap_fraction(x,g.hx) * overlap_fraction(y,g.hy);
            const double penalty = fraction / g.eps2;
            double rhs = 1. - fraction + penalty * sin(x+y);
            if (i == 1) rhs += sin(-1. + y) * g.xx;
            if (i == g.m - 1) rhs += sin(1. + y) * g.xx;
            if (j == 1) rhs += sin(x - 1.) * g.yy;
            if (j == g.n - 1) rhs += sin(x + 1.) * g.yy;
            v.diag[k] = 2. * g.xx + 2. * g.yy + penalty;
            v.b[k] = v.r[k] = rhs;
            v.p[k] = rhs / v.diag[k];
            s.a += rhs * v.p[k];
        } else if (stage == Apply) {
            const double p = v.p[k];
            const double ap = v.diag[k] * p - (v.p[k-ld] + v.p[k+ld])*g.xx
                                            - (v.p[k-1] + v.p[k+1])*g.yy;
            v.ap[k] = ap;
            s.a += p * ap;
            s.b += p * p;
        } else if (stage == Update) {
            v.w[k] += factor * v.p[k];
            const double r = v.r[k] -= factor * v.ap[k];
            s.a += r * r / v.diag[k];
        } else if (stage == Direction) {
            v.p[k] = v.r[k] / v.diag[k] + factor * v.p[k];
        } else {
            s.a += v.r[k] * v.r[k];
            s.b += (v.b[k] + v.r[k]) * v.w[k];
        }
    }
    if (stage != Direction) {
        s = warp_sum(s);
        if (!(thread & 31)) partial[thread / 32] = s;
    }
}

struct Times {
    enum Field { Start, Init, Ap, Wr, P, Reduce, D2H, H2D, Halo, Collective, Finish, Solve, Total, Count };
    double values[Count]{};
    template<class Fn> void measure(Field field, Fn fn) {
        const double began = seconds();
        fn();
        values[field] += seconds() - began;
    }
};

int main(int argc, char** argv) {
    const double overall = seconds();
    int rank, count;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &count);
    MPI_Comm node;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
    int local, ranks_here;
    MPI_Comm_rank(node, &local);
    MPI_Comm_size(node, &ranks_here);
    MPI_Comm_free(&node);
    const Options opt = parse_args(argc, argv);
    if (count > 2 || opt.M < 3 || opt.N < 3 || opt.delta <= 0 || opt.checkJ) {
        if (!rank) std::fprintf(stderr, "Usage: mpiexec -n 1|2 ./cuda M N [-d tolerance] [-k steps] [-o solution.bin]\n");
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
    Params par; par.init(opt.M,opt.N);
    const int q = (par.M-1)/count, extra=(par.M-1)%count;
    const Grid grid{par.M,par.N,1+rank*q+std::min(rank,extra),q+(rank<extra),
                    par.h1,par.h2,par.ih1sq,par.ih2sq,par.eps2};
    int devices;
    CUDA(cudaGetDeviceCount(&devices));
    if (devices < ranks_here) {
        std::fprintf(stderr, "rank %d: %d GPU visible for %d local ranks\n",rank,devices,ranks_here);
        MPI_Abort(MPI_COMM_WORLD,3);
    }
    CUDA(cudaSetDevice(local));
    CUDA(cudaFree(nullptr));
    cudaDeviceProp prop;
    CUDA(cudaGetDeviceProperties(&prop,local));
    size_t free_bytes,total_bytes;
    CUDA(cudaMemGetInfo(&free_bytes,&total_bytes));
    constexpr int threads=256;
    const int ld=grid.n+1;
    const size_t cells=size_t(grid.rows+2)*ld, bytes=cells*sizeof(double);
    const int blocks=int(std::min((size_t(grid.rows)*(grid.n-1)+threads-1)/threads,
                                  size_t(prop.multiProcessorCount)*16));
    const int partial_count=blocks*threads/32;
    const size_t needed=6*bytes+(partial_count+1)*sizeof(Sums);
    std::printf("GPU rank=%d device=%d cc=%d.%d work_bytes=%zu free_bytes=%zu total_bytes=%zu name=%s\n",
                rank,local,prop.major,prop.minor,needed,free_bytes,total_bytes,prop.name);
    if (needed >= free_bytes) MPI_Abort(MPI_COMM_WORLD,4);
    Vectors v{};
    for (double** ptr : {&v.w,&v.r,&v.p,&v.ap,&v.diag,&v.b}) CUDA(cudaMalloc((void**)ptr,bytes));
    Sums *partial,*result;
    CUDA(cudaMalloc((void**)&partial,partial_count*sizeof(Sums)));
    CUDA(cudaMalloc((void**)&result,sizeof(Sums)));
    CUDA(cudaMemset(v.w,0,bytes));
    CUDA(cudaMemset(v.p,0,bytes));
    CUDA(cudaDeviceSynchronize());
    std::vector<double> send(ld),recv(ld);
    Times time;
    time.values[Times::Start]=seconds()-overall;
    auto sync=[](){ CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize()); };
    auto sum=[&](){
        Sums host,global;
        time.measure(Times::Reduce,[&]{final_sum<<<1,32>>>(partial,partial_count,result);sync();});
        time.measure(Times::D2H,[&]{CUDA(cudaMemcpy(&host,result,sizeof(host),cudaMemcpyDeviceToHost));});
        double in[2]={host.a,host.b},out[2];
        time.measure(Times::Collective,[&]{MPI_Allreduce(in,out,2,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);});
        global={out[0],out[1]};
        return global;
    };
    auto edge=[&](int peer,int sendrow,int recvrow){
        time.measure(Times::D2H,[&]{CUDA(cudaMemcpy(send.data(),v.p+size_t(sendrow)*ld,ld*sizeof(double),cudaMemcpyDeviceToHost));});
        time.measure(Times::Halo,[&]{MPI_Sendrecv(send.data(),ld,MPI_DOUBLE,peer,1,recv.data(),ld,MPI_DOUBLE,peer,1,MPI_COMM_WORLD,MPI_STATUS_IGNORE);});
        time.measure(Times::H2D,[&]{CUDA(cudaMemcpy(v.p+size_t(recvrow)*ld,recv.data(),ld*sizeof(double),cudaMemcpyHostToDevice));});
    };
    time.measure(Times::Init,[&]{sweep<Initialize><<<blocks,threads>>>(grid,v,0.,partial);sync();});
    double zr=sum().a,dnorm=0.;
    const double began=seconds();
    const long long dimension=1LL*(grid.m-1)*(grid.n-1);
    const long long maxit=opt.steps>0?std::min(dimension,static_cast<long long>(opt.steps)):dimension;
    long long it=0;
    for (;it<maxit;) {
        ++it;
        if (rank>0) edge(rank-1,1,0);
        if (rank+1<count) edge(rank+1,grid.rows,grid.rows+1);
        time.measure(Times::Ap,[&]{sweep<Apply><<<blocks,threads>>>(grid,v,0.,partial);sync();});
        const Sums dots=sum();
        if (!(dots.a>0.) || !std::isfinite(dots.a)) MPI_Abort(MPI_COMM_WORLD,5);
        const double alpha=zr/dots.a;
        dnorm=std::abs(alpha)*std::sqrt(par.hh*dots.b);
        time.measure(Times::Wr,[&]{sweep<Update><<<blocks,threads>>>(grid,v,alpha,partial);sync();});
        const double next=sum().a;
        if (dnorm<opt.delta) break;
        const double beta=next/zr;
        zr=next;
        time.measure(Times::P,[&]{sweep<Direction><<<blocks,threads>>>(grid,v,beta,partial);sync();});
    }
    time.values[Times::Solve]=seconds()-began;
    const double finishing=seconds();
    sweep<Diagnose><<<blocks,threads>>>(grid,v,0.,partial);sync();
    const Sums diagnostic=sum();
    if (!opt.out.empty()) {
        constexpr size_t max_output_cells=4000000;
        if (size_t(grid.m+1)*ld>max_output_cells) MPI_Abort(MPI_COMM_WORLD,6);
        std::vector<double> owned(size_t(grid.rows)*ld);
        time.measure(Times::D2H,[&]{CUDA(cudaMemcpy(owned.data(),v.w+ld,owned.size()*sizeof(double),cudaMemcpyDeviceToHost));});
        std::vector<double> solution(rank==0?size_t(grid.m+1)*ld:0);
        std::vector<int> lengths(count), starts(count);
        for(int i=0;i<count;++i) { lengths[i]=(q+(i<extra))*ld; starts[i]=(1+i*q+std::min(i,extra))*ld; }
        time.measure(Times::Collective,[&]{MPI_Gatherv(owned.data(),int(owned.size()),MPI_DOUBLE,solution.data(),lengths.data(),starts.data(),MPI_DOUBLE,0,MPI_COMM_WORLD);});
        if (!rank) {
            for(int i=0;i<=grid.m;++i) for(int j=0;j<=grid.n;++j)
                if(i==0||i==grid.m||j==0||j==grid.n) solution[size_t(i)*ld+j]=v0(par.x(i),par.y(j));
            write_solution(opt.out.c_str(),par,solution);
        }
    }
    for(double* ptr:{v.w,v.r,v.p,v.ap,v.diag,v.b}) CUDA(cudaFree(ptr));
    CUDA(cudaFree(partial)); CUDA(cudaFree(result));
    time.values[Times::Finish]=seconds()-finishing;
    time.values[Times::Total]=seconds()-overall;
    double times[Times::Count]{};
    MPI_Reduce(time.values,times,Times::Count,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
    const double before_finalize=seconds();
    MPI_Finalize();
    const double finalize=seconds()-before_finalize;
    if (!rank) {
        std::printf("RESULT code=cuda M=%d N=%d procs=%d threads=1 iters=%lld dnorm=%.8e rnorm=%.8e J=%.12e converged=%d\n",
            opt.M,opt.N,count,it,dnorm,std::sqrt(par.hh*diagnostic.a),-.5*par.hh*diagnostic.b,dnorm<opt.delta);
        const char* names[]={"start","init","ap","wr","p","gpu_reduce","d2h","h2d","halo","collective","finish","solve","total"};
        std::printf("PROFILE");
        for (int i=0;i<Times::Count;++i) std::printf(" %s=%.9f",names[i],times[i]);
        std::printf(" finalize_rank0=%.9f\n",finalize);
    }
    return dnorm<opt.delta||opt.steps>0?0:7;
}

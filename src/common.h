#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace prob {
constexpr double A1 = -1.0, B1 = 1.0, A2 = -1.0, B2 = 1.0;

inline double v0(double x, double y) { return std::sin(x + y); }

inline double overlap(double lo, double hi, double a, double b) {
    double l = std::max(lo, a), r = std::min(hi, b);
    return r > l ? r - l : 0.0;
}

inline double snap01(double t) {
    if (t > 1.0 - 1e-12) return 1.0;
    if (t < 1e-12) return 0.0;
    return t;
}

inline double hat_fraction(double x, double y, double h1, double h2) {
    double fx = snap01(overlap(x - 0.5 * h1, x + 0.5 * h1, 0.0, 1.0) / h1);
    double fy = snap01(overlap(y - 0.5 * h2, y + 0.5 * h2, 0.0, 1.0) / h2);
    return fx * fy;
}

struct Params {
    int M = 80, N = 80;
    double h1, h2, eps2;
    double ih1sq, ih2sq;
    double hh;
    void init(int M_, int N_) {
        M = M_; N = N_;
        h1 = (B1 - A1) / M; h2 = (B2 - A2) / N;
        double h = std::max(h1, h2);
        eps2 = h * h * h * h;
        ih1sq = 1.0 / (h1 * h1); ih2sq = 1.0 / (h2 * h2);
        hh = h1 * h2;
    }
    double x(int i) const { return A1 + i * h1; }
    double y(int j) const { return A2 + j * h2; }
};

struct NodeCoef {
    double D, B;
};

inline NodeCoef node_coef(const Params& P, int i, int j) {
    double x = P.x(i), y = P.y(j);
    double fh = hat_fraction(x, y, P.h1, P.h2);
    double Q = fh / P.eps2;
    double F = 1.0 - fh;
    NodeCoef c;
    c.D = 2.0 * P.ih1sq + 2.0 * P.ih2sq + Q;
    c.B = F + Q * v0(x, y);
    if (i == 1)       c.B += v0(P.x(0), y) * P.ih1sq;
    if (i == P.M - 1) c.B += v0(P.x(P.M), y) * P.ih1sq;
    if (j == 1)       c.B += v0(x, P.y(0)) * P.ih2sq;
    if (j == P.N - 1) c.B += v0(x, P.y(P.N)) * P.ih2sq;
    return c;
}

inline void write_solution(const char* path, const Params& P, const std::vector<double>& W) {
    FILE* f = std::fopen(path, "wb");
    if (!f) { std::perror("fopen"); return; }
    int32_t mn[2] = {P.M, P.N};
    std::fwrite(mn, sizeof(int32_t), 2, f);
    std::fwrite(W.data(), sizeof(double), W.size(), f);
    std::fclose(f);
}

struct Options {
    int M = 80, N = 80;
    double delta = 1e-8;
    std::string out;
    bool checkJ = false;
    int threads = 0;
    long steps = 0;
};

inline Options parse_args(int argc, char** argv) {
    Options o;
    int pos = 0;
    for (int a = 1; a < argc; ++a) {
        std::string s = argv[a];
        if (s == "-d" && a + 1 < argc) o.delta = std::atof(argv[++a]);
        else if (s == "-o" && a + 1 < argc) o.out = argv[++a];
        else if (s == "-t" && a + 1 < argc) o.threads = std::atoi(argv[++a]);
        else if (s == "-k" && a + 1 < argc) o.steps = std::atol(argv[++a]);
        else if (s == "-j") o.checkJ = true;
        else if (pos == 0) { o.M = std::atoi(argv[a]); ++pos; }
        else if (pos == 1) { o.N = std::atoi(argv[a]); ++pos; }
    }
    return o;
}
}

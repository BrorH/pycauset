// 4D links from coordinates, measured (workstream 7 item 8; FIELDS_ON_RELATIONS.md §4). A
// prototype kept for the numbers, as cell_pruning_4d.cpp: the links of a sprinkle into the 4D
// Minkowski diamond by two routes, which give the same edges (checked):
//
//   bits:   every row of the relation from the pair test into stored bits (n^2/16 bytes), then the
//           reduction family's walk (Reduction.cpp): j is a link of i when no earlier link's
//           future, ORed into a cover, holds it.
//   points: no stored bits. Row i from the pair test into a scratch row, then the same walk with
//           the cover replaced by pair tests: j is a link of i when no link m of i found so far
//           has m < j (the walk's own question, asked of the points). Memory O(n + links).
//
//     g++ -O3 -march=native -fopenmp -ffp-contract=off benchmarks/links_4d.cpp -o l4
//     ./l4 100000 [routes: any of b p o c f] [seed] [K]   (o: the route built, oldest links first)
//
// The pair test is MinkowskiDiamond's (dt > 0 and dt*dt > dx*dx + dy*dy + dz*dz, in that order).
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <omp.h>

static uint64_t n;
static std::vector<double> T, X, Y, Z;  // time-sorted, column-major as the engine stores them

static inline bool prec(uint64_t i, uint64_t j) {
    const double ex = X[j] - X[i], ey = Y[j] - Y[i], ez = Z[j] - Z[i];
    double s = 0.0;
    s += ex * ex;
    s += ey * ey;
    s += ez * ez;
    const double dt = T[j] - T[i];
    return (dt > 0.0) & (dt * dt > s);
}

// Row i's bits for columns i+1 .. n-1 (bit b = column i + 1 + b), the engine's triangle layout.
static void row_bits(uint64_t i, uint64_t* row) {
    const uint64_t nb = n - 1 - i, nw = (nb + 63) / 64;
    const double ti = T[i], xi = X[i], yi = Y[i], zi = Z[i];
    for (uint64_t w = 0; w < nw; ++w) {
        const uint64_t j0 = i + 1 + w * 64, m = std::min<uint64_t>(64, nb - w * 64);
        uint64_t word = 0;
#pragma omp simd reduction(| : word)
        for (uint64_t b = 0; b < m; ++b) {
            const uint64_t j = j0 + b;
            const double ex = X[j] - xi, ey = Y[j] - yi, ez = Z[j] - zi;
            double s = 0.0;
            s += ex * ex;
            s += ey * ey;
            s += ez * ez;
            const double dt = T[j] - ti;
            word |= static_cast<uint64_t>((dt > 0.0) & (dt * dt > s)) << b;
        }
        row[w] = word;
    }
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Links {
    std::vector<uint64_t> start;  // per row
    std::vector<uint32_t> cols;
};

static Links collect(std::vector<std::vector<uint32_t>>& per_row) {
    Links L;
    L.start.resize(n + 1);
    for (uint64_t i = 0; i < n; ++i) L.start[i + 1] = L.start[i] + per_row[i].size();
    L.cols.reserve(L.start[n]);
    for (auto& r : per_row) L.cols.insert(L.cols.end(), r.begin(), r.end());
    return L;
}

static Links route_bits(double& t_build, double& t_walk) {
    const uint64_t stride_words = (n + 63) / 64;  // padded rows: simple, a little more than n^2/16
    std::vector<uint64_t> bits;
    double t0 = now();
    bits.assign(n * stride_words, 0);
#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < (int64_t)n; ++i) row_bits(i, bits.data() + i * stride_words);
    t_build = now() - t0;
    t0 = now();
    std::vector<std::vector<uint32_t>> per_row(n);
#pragma omp parallel
    {
        std::vector<uint64_t> covered(stride_words + 2);
#pragma omp for schedule(dynamic, 8)
        for (int64_t i = 0; i < (int64_t)n; ++i) {
            const uint64_t nbits = n - 1 - i;
            if (!nbits) continue;
            const uint64_t* row = bits.data() + i * stride_words;
            std::fill(covered.begin(), covered.end(), 0);
            for (uint64_t q = 0; q * 64 < nbits; ++q) {
                uint64_t b = row[q];
                while (b) {
                    const uint64_t t = std::countr_zero(b);
                    b &= b - 1;
                    const uint64_t j = i + 1 + q * 64 + t;
                    if ((covered[j >> 6] >> (j & 63)) & 1) continue;
                    per_row[i].push_back(j);
                    const uint64_t jb = n - 1 - j;
                    if (!jb) continue;
                    const uint64_t* rj = bits.data() + j * stride_words;
                    const uint64_t s = j + 1, sw = s >> 6, sh = s & 63;
                    for (uint64_t p = 0; p * 64 < jb; ++p) {
                        const uint64_t w = rj[p];
                        covered[sw + p] |= w << sh;
                        if (sh) covered[sw + p + 1] |= w >> (64 - sh);
                    }
                }
            }
        }
    }
    t_walk = now() - t0;
    return collect(per_row);
}

static std::atomic<uint64_t> tests{0}, scans{0}, visits{0};

static Links route_points() {
    std::vector<std::vector<uint32_t>> per_row(n);
#pragma omp parallel
    {
        std::vector<uint64_t> row((n + 63) / 64 + 1);
        std::vector<double> lt, lx, ly, lz;  // the links found so far, SoA
        uint64_t my_tests = 0;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < (int64_t)n; ++i) {
            const uint64_t nbits = n - 1 - i;
            if (!nbits) continue;
            row_bits(i, row.data());
            lt.clear(); lx.clear(); ly.clear(); lz.clear();
            for (uint64_t q = 0; q * 64 < nbits; ++q) {
                uint64_t b = row[q];
                while (b) {
                    const uint64_t t = std::countr_zero(b);
                    b &= b - 1;
                    const uint64_t j = i + 1 + q * 64 + t;
                    // Is j preceded by a link found so far? Blocks of 8, newest first (a link
                    // close in time to j is the likeliest to precede it), stop at the first hit.
                    const double tj = T[j], xj = X[j], yj = Y[j], zj = Z[j];
                    const int64_t L = lt.size();
                    bool cov = false;
                    for (int64_t e = L; e > 0 && !cov; e -= 8) {
                        const int64_t s0 = std::max<int64_t>(0, e - 8);
                        int hit = 0;
#pragma omp simd reduction(| : hit)
                        for (int64_t k = s0; k < e; ++k) {
                            const double ex = xj - lx[k], ey = yj - ly[k], ez = zj - lz[k];
                            double s = 0.0;
                            s += ex * ex;
                            s += ey * ey;
                            s += ez * ez;
                            const double dt = tj - lt[k];
                            hit |= (dt > 0.0) & (dt * dt > s);
                        }
                        my_tests += e - s0;
                        cov = hit;
                    }
                    if (cov) continue;
                    per_row[i].push_back(j);
                    lt.push_back(tj); lx.push_back(xj); ly.push_back(yj); lz.push_back(zj);
                }
            }
        }
        tests += my_tests;
    }
    return collect(per_row);
}

static Links route_points_old_first() {
    std::vector<std::vector<uint32_t>> per_row(n);
#pragma omp parallel
    {
        std::vector<uint64_t> row((n + 63) / 64 + 1);
        std::vector<double> lt, lx, ly, lz;  // the links found so far, SoA
        uint64_t my_tests = 0;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < (int64_t)n; ++i) {
            const uint64_t nbits = n - 1 - i;
            if (!nbits) continue;
            row_bits(i, row.data());
            lt.clear(); lx.clear(); ly.clear(); lz.clear();
            for (uint64_t q = 0; q * 64 < nbits; ++q) {
                uint64_t b = row[q];
                while (b) {
                    const uint64_t t = std::countr_zero(b);
                    b &= b - 1;
                    const uint64_t j = i + 1 + q * 64 + t;
                    // Is j preceded by a link found so far? Blocks of 8, newest first (a link
                    // close in time to j is the likeliest to precede it), stop at the first hit.
                    const double tj = T[j], xj = X[j], yj = Y[j], zj = Z[j];
                    const int64_t L = lt.size();
                    bool cov = false;
                    for (int64_t s0 = 0; s0 < L && !cov; s0 += 8) {
                        const int64_t e = std::min<int64_t>(L, s0 + 8);
                        int hit = 0;
#pragma omp simd reduction(| : hit)
                        for (int64_t k = s0; k < e; ++k) {
                            const double ex = xj - lx[k], ey = yj - ly[k], ez = zj - lz[k];
                            double s = 0.0;
                            s += ex * ex;
                            s += ey * ey;
                            s += ez * ez;
                            const double dt = tj - lt[k];
                            hit |= (dt > 0.0) & (dt * dt > s);
                        }
                        my_tests += e - s0;
                        cov = hit;
                    }
                    if (cov) continue;
                    per_row[i].push_back(j);
                    lt.push_back(tj); lx.push_back(xj); ly.push_back(yj); lz.push_back(zj);
                }
            }
        }
        tests += my_tests;
    }
    return collect(per_row);
}

// The points route with the links of row i grouped by direction from i (a cube map of K x K
// cells a face): each group keeps its earliest time and a box of its spatial coordinates, and a
// group none of whose points can precede j (t_j - t_min below the box's distance from x_j, with a
// margin) is skipped. The groups only skip work: every remaining pair gets the pair test.
static int K = 4;
static Links route_cells() {
    std::vector<std::vector<uint32_t>> per_row(n);
    const int G = 6 * K * K;
#pragma omp parallel
    {
        std::vector<uint64_t> row((n + 63) / 64 + 1);
        struct Group { std::vector<double> t, x, y, z; };
        std::vector<Group> g(G);
        std::vector<double> btmin(G, 1e300), blo[3], bhi[3];
        for (int c = 0; c < 3; ++c) { blo[c].assign(G, 0.0); bhi[c].assign(G, 0.0); }
        std::vector<char> flag(G);
        std::vector<int> used;
        uint64_t my_tests = 0, my_scans = 0, my_visits = 0;
#pragma omp for schedule(dynamic, 16)
        for (int64_t i = 0; i < (int64_t)n; ++i) {
            const uint64_t nbits = n - 1 - i;
            if (!nbits) continue;
            row_bits(i, row.data());
            for (int u : used) { g[u].t.clear(); g[u].x.clear(); g[u].y.clear(); g[u].z.clear(); btmin[u] = 1e300; }
            used.clear();
            const double xi = X[i], yi = Y[i], zi = Z[i];
            for (uint64_t q = 0; q * 64 < nbits; ++q) {
                uint64_t b = row[q];
                while (b) {
                    const uint64_t t = std::countr_zero(b);
                    b &= b - 1;
                    const uint64_t j = i + 1 + q * 64 + t;
                    const double tj = T[j], xj = X[j], yj = Y[j], zj = Z[j];
                    // j's group: the face of the largest |component| of x_j - x_i, two coordinates.
                    const double d[3] = {xj - xi, yj - yi, zj - zi};
                    int ax = 0;
                    for (int c = 1; c < 3; ++c) if (std::fabs(d[c]) > std::fabs(d[ax])) ax = c;
                    const double m = std::fabs(d[ax]);
                    int gid = 0;
                    if (m > 0) {
                        const double u = d[(ax + 1) % 3] / m, v = d[(ax + 2) % 3] / m;
                        int a = std::min(K - 1, int((u + 1) * 0.5 * K)), bb = std::min(K - 1, int((v + 1) * 0.5 * K));
                        gid = ((ax * 2 + (d[ax] < 0)) * K + a) * K + bb;
                    }
                    auto covered_by = [&](const Group& h) {
                        const int64_t L = h.t.size();
                        for (int64_t e = L; e > 0; e -= 8) {
                            const int64_t s0 = std::max<int64_t>(0, e - 8);
                            int hit = 0;
#pragma omp simd reduction(| : hit)
                            for (int64_t k = s0; k < e; ++k) {
                                const double ex = xj - h.x[k], ey = yj - h.y[k], ez = zj - h.z[k];
                                double s = 0.0;
                                s += ex * ex;
                                s += ey * ey;
                                s += ez * ez;
                                const double dt = tj - h.t[k];
                                hit |= (dt > 0.0) & (dt * dt > s);
                            }
                            my_tests += e - s0;
                            if (hit) return true;
                        }
                        return false;
                    };
                    bool cov = !g[gid].t.empty() && covered_by(g[gid]);
                    if (!cov) {
                        ++my_scans;
                        // Every group's bound at once (SoA), then the pair tests of those that may.
#pragma omp simd
                        for (int u = 0; u < G; ++u) {
                            const double ex = std::max(0.0, std::max(blo[0][u] - xj, xj - bhi[0][u]));
                            const double ey = std::max(0.0, std::max(blo[1][u] - yj, yj - bhi[1][u]));
                            const double ez = std::max(0.0, std::max(blo[2][u] - zj, zj - bhi[2][u]));
                            const double dt = tj - btmin[u];
                            flag[u] = (dt > 0.0) & (dt * dt * (1 + 1e-9) >= (ex * ex + ey * ey + ez * ez) * (1 - 1e-9));
                        }
                        for (int u : used) {
                            if (u == gid || !flag[u]) continue;
                            ++my_visits;
                            if (covered_by(g[u])) { cov = true; break; }
                        }
                    }
                    if (cov) continue;
                    per_row[i].push_back(j);
                    Group& h = g[gid];
                    if (h.t.empty()) {
                        used.push_back(gid);
                        btmin[gid] = tj;
                        blo[0][gid] = bhi[0][gid] = xj; blo[1][gid] = bhi[1][gid] = yj; blo[2][gid] = bhi[2][gid] = zj;
                    }
                    h.t.push_back(tj); h.x.push_back(xj); h.y.push_back(yj); h.z.push_back(zj);
                    btmin[gid] = std::min(btmin[gid], tj);
                    const double p[3] = {xj, yj, zj};
                    for (int c = 0; c < 3; ++c) { blo[c][gid] = std::min(blo[c][gid], p[c]); bhi[c][gid] = std::max(bhi[c][gid], p[c]); }
                }
            }
        }
        tests += my_tests;
        scans += my_scans;
        visits += my_visits;
    }
    return collect(per_row);
}

int main(int argc, char** argv) {
    n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20000;
    const char* routes = argc > 2 ? argv[2] : "bp";
    const uint64_t seed = argc > 3 ? std::strtoull(argv[3], nullptr, 10) : 1;
    // Uniform in the diamond |t| + |x| < 1 (rejection from the cube), sorted by t.
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(-1.0, 1.0);
    std::vector<std::array<double, 4>> P;
    P.reserve(n);
    while (P.size() < n) {
        std::array<double, 4> p{U(rng), U(rng), U(rng), U(rng)};
        if (std::fabs(p[0]) + std::sqrt(p[1] * p[1] + p[2] * p[2] + p[3] * p[3]) < 1.0) P.push_back(p);
    }
    std::sort(P.begin(), P.end(), [](auto& a, auto& b) { return a[0] < b[0]; });
    T.resize(n); X.resize(n); Y.resize(n); Z.resize(n);
    for (uint64_t k = 0; k < n; ++k) { T[k] = P[k][0]; X[k] = P[k][1]; Y[k] = P[k][2]; Z[k] = P[k][3]; }
    P.clear(); P.shrink_to_fit();
    std::printf("n=%llu threads=%d\n", (unsigned long long)n, omp_get_max_threads());
    Links a, b;
    if (std::strchr(routes, 'b')) {
        double tb, tw;
        a = route_bits(tb, tw);
        std::printf("bits:   build %.3f s  walk %.3f s  total %.3f s  (%.2f GB of bits)  links %llu (%.2f per element)\n",
                    tb, tw, tb + tw, n * ((n + 63) / 64) * 8.0 / 1e9, (unsigned long long)a.cols.size(),
                    double(a.cols.size()) / n);
    }
    if (std::strchr(routes, 'p')) {
        const double t0 = now();
        b = route_points();
        const double tp = now() - t0;
        std::printf("points: total %.3f s  links %llu  pair tests against links %.3g (%.1f per element)\n", tp,
                    (unsigned long long)b.cols.size(), double(tests.load()), double(tests.load()) / n);
    }
    if (argc > 4) K = std::atoi(argv[4]);
    if (std::strchr(routes, 'f')) {  // the floor: every row from the pair test, its bits counted
        const double t0 = now();
        uint64_t rel = 0;
#pragma omp parallel reduction(+ : rel)
        {
            std::vector<uint64_t> row((n + 63) / 64 + 1);
#pragma omp for schedule(dynamic, 16)
            for (int64_t i = 0; i < (int64_t)n; ++i) {
                const uint64_t nb = n - 1 - i;
                if (!nb) continue;
                row_bits(i, row.data());
                for (uint64_t q = 0; q * 64 < nb; ++q) rel += std::popcount(row[q]);
            }
        }
        std::printf("floor:  rows %.3f s  relations %llu (%.4f of pairs)\n", now() - t0, (unsigned long long)rel,
                    rel / (n * (n - 1) / 2.0));
    }
    Links c;
    if (std::strchr(routes, 'c')) {
        tests = 0;
        const double t0 = now();
        c = route_cells();
        const double tc = now() - t0;
        std::printf("cells:  total %.3f s  links %llu  pair tests against links %.3g (%.1f per element), K=%d\n", tc,
                    (unsigned long long)c.cols.size(), double(tests.load()), double(tests.load()) / n, K);
        std::printf("        group scans %.3g, groups visited %.3g\n", double(scans.load()), double(visits.load()));
        if (!a.cols.empty()) std::printf("same edges as bits: %s\n", (a.start == c.start && a.cols == c.cols) ? "yes" : "NO");
    }
    if (std::strchr(routes, 'o')) {
        tests = 0;
        const double t0 = now();
        Links o = route_points_old_first();
        const double to = now() - t0;
        std::printf("points, oldest links first: total %.3f s  links %llu  pair tests %.3g (%.1f per element)\n", to,
                    (unsigned long long)o.cols.size(), double(tests.load()), double(tests.load()) / n);
        if (!a.cols.empty()) std::printf("same edges as bits: %s\n", (a.start == o.start && a.cols == o.cols) ? "yes" : "NO");
    }
    if (!a.cols.empty() && !b.cols.empty())
        std::printf("same edges: %s\n", (a.start == b.start && a.cols == b.cols) ? "yes" : "NO");
}

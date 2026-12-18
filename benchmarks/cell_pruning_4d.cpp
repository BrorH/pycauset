// Cell pruning in 4D, measured (issue #13, M6; review/features/ORDER_LAYER.md §6). A throwaway-
// grade prototype kept for the numbers: C x over the points of a 4D Minkowski diamond by a
// dual-tree walk over kd cells (leaves of m points), each pair of cells decided by box bounds
// (empty: skip; full: add the cell's sum; mixed: test its pairs, or split), against the plain
// row-by-row pair test. int64 sums, so both give the same integers (checked).
//
//     g++ -O3 -march=native -fopenmp -ffp-contract=off benchmarks/cell_pruning_4d.cpp -o cp4
//     ./cp4 200000 32
//
// The box margin here is a fixed 1e-12, not the proven one a space would need.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <omp.h>
constexpr int D = 4;
struct Node { double lo[D], hi[D]; uint32_t b, e; int l = -1, r = -1; };
std::vector<double> P;  // kd order, point-major
std::vector<Node> T;
int build(std::vector<uint32_t>& idx, const std::vector<double>& Q, uint32_t b, uint32_t e, int ax, int m) {
    Node nd; nd.b = b; nd.e = e;
    for (int c = 0; c < D; ++c) { nd.lo[c] = 1e300; nd.hi[c] = -1e300; }
    for (uint32_t k = b; k < e; ++k) for (int c = 0; c < D; ++c) { nd.lo[c] = std::min(nd.lo[c], Q[idx[k]*D+c]); nd.hi[c] = std::max(nd.hi[c], Q[idx[k]*D+c]); }
    int id = T.size(); T.push_back(nd);
    if (e - b > (uint32_t)m) {
        uint32_t h = (b + e) / 2;
        std::nth_element(idx.begin()+b, idx.begin()+h, idx.begin()+e, [&](uint32_t x, uint32_t y){return Q[x*D+ax] < Q[y*D+ax];});
        int l = build(idx, Q, b, h, (ax+1)%D, m), r = build(idx, Q, h, e, (ax+1)%D, m);
        T[id].l = l; T[id].r = r;
    }
    return id;
}
// relation of A -> B: 0 empty, 1 full, 2 unknown
int rel(const Node& A, const Node& B) {
    double dtmin = B.lo[0] - A.hi[0], dtmax = B.hi[0] - A.lo[0];
    if (dtmax <= 0) return 0;
    double fmax = 0, gmin = 0;
    for (int c = 1; c < D; ++c) {
        double f = std::max(std::fabs(B.hi[c]-A.lo[c]), std::fabs(A.hi[c]-B.lo[c]));
        double g = std::max(0.0, std::max(B.lo[c]-A.hi[c], A.lo[c]-B.hi[c]));
        fmax += f*f; gmin += g*g;
    }
    const double eps = 1e-12;
    if (dtmin > 0 && dtmin > std::sqrt(fmax) + eps) return 1;
    if (dtmax < std::sqrt(gmin) - eps) return 0;
    return 2;
}
inline bool pairtest(const double* u, const double* v) {
    double dt = v[0]-u[0]; double s = 0; for (int c = 1; c < D; ++c) { double e = v[c]-u[c]; s += e*e; }
    return dt > 0 && dt*dt > s;
}
std::vector<int64_t> X, S, acc, Y;  // X in kd order; S node sums; acc node adds; Y point outputs
std::atomic<uint64_t> tested{0}, fullpairs{0};
void leafpairs(const Node& A, const Node& B) {
    uint64_t t = 0;
    for (uint32_t a = A.b; a < A.e; ++a) {
        int64_t s = 0;
        const double* u = &P[a*D];
        for (uint32_t b = B.b; b < B.e; ++b) s += pairtest(u, &P[b*D]) ? X[b] : 0;
        __atomic_fetch_add(&Y[a], s, __ATOMIC_RELAXED);
        t += B.e - B.b;
    }
    tested += t;
}
void walk(int a, int b) {
    const Node &A = T[a], &B = T[b];
    int r = rel(A, B);
    if (r == 0) return;
    if (r == 1) { __atomic_fetch_add(&acc[a], S[b], __ATOMIC_RELAXED); fullpairs += uint64_t(A.e-A.b)*(B.e-B.b); return; }
    bool al = A.l < 0, bl = B.l < 0;
    if (al && bl) return leafpairs(A, B);
    bool splitA = bl || (!al && A.e-A.b >= B.e-B.b);
    if (splitA) {
        if (A.e - A.b > 4096) {
#pragma omp task
            walk(A.l, b);
#pragma omp task
            walk(A.r, b);
        } else { walk(A.l, b); walk(A.r, b); }
    } else {
        if (B.e - B.b > 4096) {
#pragma omp task
            walk(a, B.l);
#pragma omp task
            walk(a, B.r);
        } else { walk(a, B.l); walk(a, B.r); }
    }
}
int64_t sums(int id) { Node& n = T[id]; if (n.l < 0) { int64_t s=0; for (uint32_t k=n.b;k<n.e;++k) s+=X[k]; return S[id]=s; } return S[id]=sums(n.l)+sums(n.r); }
void push(int id, int64_t add) { Node& n = T[id]; add += acc[id]; if (n.l < 0) { for (uint32_t k=n.b;k<n.e;++k) Y[k]+=add; return; } push(n.l, add); push(n.r, add); }
int main(int argc, char** argv) {
    uint64_t n = atoll(argv[1]); int m = atoi(argv[2]);
    std::mt19937_64 rng(1); std::uniform_real_distribution<double> U(0,1), V(-0.5,0.5);
    std::vector<double> Q; Q.reserve(n*D);
    while (Q.size() < n*D) { double t=U(rng), x=V(rng), y=V(rng), z=V(rng); if (std::sqrt(x*x+y*y+z*z) < std::min(t,1-t)) { Q.push_back(t);Q.push_back(x);Q.push_back(y);Q.push_back(z);} }
    // time sort (labels)
    std::vector<uint32_t> ord(n); std::iota(ord.begin(), ord.end(), 0);
    std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b){return Q[a*D]<Q[b*D];});
    std::vector<double> Qs(n*D); for (uint64_t k=0;k<n;++k) for(int c=0;c<D;++c) Qs[k*D+c]=Q[ord[k]*D+c];
    std::vector<int64_t> x(n); for (auto& v : x) v = (int64_t)(rng()%2001) - 1000;
    // reference: plain rows over the time order (the points rows route), parallel
    std::vector<int64_t> yref(n);
    auto t0 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 64)
    for (int64_t i = 0; i < (int64_t)n; ++i) { int64_t s=0; const double* u=&Qs[i*D]; for (uint64_t j=i+1;j<n;++j) s += pairtest(u,&Qs[j*D]) ? x[j] : 0; yref[i]=s; }
    double trows = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    // dual tree
    t0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> idx(n); std::iota(idx.begin(), idx.end(), 0);
    T.clear(); int root = build(idx, Qs, 0, n, 0, m);
    P.resize(n*D); X.resize(n); for (uint64_t k=0;k<n;++k){ for(int c=0;c<D;++c) P[k*D+c]=Qs[idx[k]*D+c]; }
    double tbuild = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    t0 = std::chrono::steady_clock::now();
    for (uint64_t k=0;k<n;++k) X[k]=x[idx[k]];
    S.assign(T.size(),0); acc.assign(T.size(),0); Y.assign(n,0);
    sums(root);
#pragma omp parallel
#pragma omp single
    walk(root, root);
    push(root, 0);
    double twalk = std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    bool ok = true; for (uint64_t k=0;k<n;++k) if (Y[k]!=yref[idx[k]]) { ok=false; break; }
    double pairs = double(n)*(n-1)/2;
    printf("n=%lu m=%d rows %.3fs | tree build %.3fs, walk %.3fs (%.2fx rows) | tested %.3f of pairs, full %.3f | %s\n",
           n, m, trows, tbuild, twalk, trows/twalk, tested/pairs/2, fullpairs/pairs, ok?"exact":"MISMATCH");
}

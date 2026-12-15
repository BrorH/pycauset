// Cost of exact (fixed-point) sums in a bit pass: documentation/dev/design/ORDER_LAYER.md §6.
// A toy of the stored kernel's innermost loop (bit_rows_tile in CpuSolverMatvec.cpp): one random
// strict triangle of density p, a W-wide gather and scatter per set bit, in float64 against two
// int64 parts per value (the adds only; the split before and the rounding after are O(n w)).
// One thread. Build and run:
//   g++ -O3 -std=c++20 -ffp-contract=off benchmarks/exact_sums_pass.cpp -o /tmp/exact_sums_pass
//   /tmp/exact_sums_pass 12000 0.05
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

template <typename T, int L>
__attribute__((target("avx2"))) void pass(uint64_t n, const std::vector<std::vector<uint64_t>>& rows, const T* x,
                                          T* up, T* y) {
    for (uint64_t i = 0; i < n; ++i) {
        T a[L], xi[L];
        for (int l = 0; l < L; ++l) a[l] = 0, xi[l] = x[i * L + l];
        const auto& r = rows[i];
        for (uint64_t q = 0; q < r.size(); ++q) {
            uint64_t bits = r[q];
            while (bits) {
                const uint64_t j = i + 1 + q * 64 + std::countr_zero(bits);
                const T* xj = x + j * L;
                T* yj = y + j * L;
                for (int l = 0; l < L; ++l) a[l] += xj[l];
                for (int l = 0; l < L; ++l) yj[l] += xi[l];
                bits &= bits - 1;
            }
        }
        for (int l = 0; l < L; ++l) up[i * L + l] = a[l];
    }
}

int main(int argc, char** argv) {
    if (argc < 3) return std::fprintf(stderr, "usage: %s n density\n", argv[0]), 1;
    const uint64_t n = std::strtoull(argv[1], nullptr, 10);
    const double p = std::atof(argv[2]);
    std::mt19937_64 g(1);
    std::bernoulli_distribution b(p);
    std::vector<std::vector<uint64_t>> rows(n);
    uint64_t set = 0;
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t len = n - i - 1;
        rows[i].assign((len + 63) / 64, 0);
        for (uint64_t k = 0; k < len; ++k)
            if (b(g)) rows[i][k / 64] |= uint64_t{1} << (k % 64), ++set;
    }
    auto run = [&](auto tag, auto width, const char* name) {
        using T = decltype(tag);
        constexpr int L = decltype(width)::value;
        std::vector<T> x(n * L, T(1)), up(n * L), y(n * L);
        double best = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            std::fill(y.begin(), y.end(), T(0));
            const auto t0 = std::chrono::steady_clock::now();
            pass<T, L>(n, rows, x.data(), up.data(), y.data());
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::printf("%-24s %.3f s  %.2f ns per set bit\n", name, best, best * 1e9 / double(set));
    };
    run(double{}, std::integral_constant<int, 1>{}, "float64, w = 1");
    run(int64_t{}, std::integral_constant<int, 2>{}, "int64 x 2 parts, w = 1");
    run(double{}, std::integral_constant<int, 4>{}, "float64, w = 4");
    run(int64_t{}, std::integral_constant<int, 8>{}, "int64 x 2 parts, w = 4");
    run(double{}, std::integral_constant<int, 8>{}, "float64, w = 8");
    run(int64_t{}, std::integral_constant<int, 16>{}, "int64 x 2 parts, w = 8");
}

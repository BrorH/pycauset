#pragma once
// The progress line's time left (LongRun.cpp's watcher; one estimator for every operation).
//
// A run's fraction done rarely grows at one rate: an iterative solve's convergence slows pass
// after pass, a disk-bound loop slows once the page cache is full. The time left as
// "time so far x (1 - f) / f" assumes the average rate holds: eigvals_skew at n = 1,000,000 said
// about 58 min left at 2% and still about 57 min at 73%, after 2 h 29 min; its solve ended at
// 3 h 45 min.
// Here instead:
// - the rate is the recent one: the fraction gained over the last half of the time so far
//   (at least 10 s; until 20 s the average, as before). Where nothing was gained in that
//   window, the window reaches back to the last gain, so a stall shows a growing estimate.
// - a slowing rate is extrapolated: where the window's newer half gained less than its older
//   half, the fraction is taken to follow a power of the time (f ~ t^p, p < 1, fitted over the
//   window), and the time left is the geometric mean of the recent-rate figure and that
//   model's, the model's held to at most 4 times the other (it is sensitive to noise).
// - the line shows a smoothed figure: the last one counted down by the time passed, moved
//   towards the new one by dt / tau, tau = max(5 s, a tenth of the time so far), and by
//   4 dt / tau towards a lower one, so it neither jumps nor lags behind an end that came closer.
// - progress may come in units of work rather than a fraction (report_work, LongRun.hpp: the
//   block solver's products done and forecast in all): the rate is then the units' rate, steady
//   where a product takes the same time each pass, and the forecast says how many are left.
// Replayed on that run's log (its percentages, rounded to 1%, once a minute; the solve reached
// 99% at 3 h 45 min), the figure's mean error (|log(estimate / true)|) is 0.64, a factor 1.9,
// where the average rate's was 0.81 (2.2), and was 2-3 times short through the whole middle of
// the run (at 50%: 2 h 00 min where 2 h 44 min were left; it said 57 min). It is still long
// near the end, where the solve's convergence sped up again: no figure from the time alone
// foresees that. A steady rate gives the same figure as before. tests/engine/test_long_runs.py
// replays it.
// Values never depend on any of it.

#include <cstddef>
#include <utility>
#include <vector>

namespace pycauset::core {

class TimeLeft {
public:
    // Forget the history: a new loop, step or phase starts.
    void reset();
    // One sample: `t` seconds since the progress source started, `done` of `total` units done
    // (a fraction: total 1). Returns the seconds left to show, or -1 while there is none.
    double update(double t, double done, double total = 1.0);

private:
    double raw(double total) const;  // this sample's figure, unsmoothed
    double at(double t) const;   // the fraction at time t, interpolated between samples
    std::vector<std::pair<double, double>> samples_;  // (t, done), at most kMaxSamples (thinned)
    double shown_ = -1.0, shown_t_ = 0.0;
    static constexpr size_t kMaxSamples = 256;
};

}  // namespace pycauset::core

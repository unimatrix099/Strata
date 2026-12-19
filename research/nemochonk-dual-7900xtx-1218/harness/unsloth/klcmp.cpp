// klcmp REF.bin OTHER.bin [tags.json-free]: KL(P_ref || P_other), top-1 agreement and reference top-1 probability over
// records of 262144 float32 logits (engine --logits-batch).  Prints the mean, the worst records, and per-text means.
#include <cstdio>
#include <cmath>
#include <vector>
#include <algorithm>
int main(int argc, char** argv) {
    const int V = 262144; FILE* a = fopen(argv[1], "rb"); FILE* b = fopen(argv[2], "rb");
    if (!a || !b) { printf("cannot open\n"); return 1; }
    const int per_text = argc > 3 ? atoi(argv[3]) : 16;
    std::vector<float> x(V), y(V); std::vector<double> kls; int same = 0, n = 0; double psum = 0;
    while (fread(x.data(), 4, V, a) == (size_t)V && fread(y.data(), 4, V, b) == (size_t)V) {
        float mx = x[0], my = y[0]; int ix = 0, iy = 0;
        for (int i = 1; i < V; ++i) { if (x[i] > mx) { mx = x[i]; ix = i; } if (y[i] > my) { my = y[i]; iy = i; } }
        double zx = 0, zy = 0;
        for (int i = 0; i < V; ++i) { zx += std::exp((double)x[i] - mx); zy += std::exp((double)y[i] - my); }
        const double lzx = std::log(zx), lzy = std::log(zy); double kl = 0;
        for (int i = 0; i < V; ++i) { const double lp = (double)x[i] - mx - lzx; const double p = std::exp(lp); if (p > 1e-12) kl += p * (lp - ((double)y[i] - my - lzy)); }
        kls.push_back(kl); same += (ix == iy); psum += 1.0 / zx; ++n;
    }
    double m = 0; for (double k : kls) m += k; m /= std::max(n, 1);
    std::vector<double> s = kls; std::sort(s.begin(), s.end());
    printf("records %d | mean KL %.5f | median %.5f | p90 %.5f | max %.5f | top-1 same %d/%d = %.2f%% | ref top-1 prob %.3f\n",
           n, m, s[n / 2], s[n * 9 / 10], s[n - 1], same, n, 100.0 * same / std::max(n, 1), psum / std::max(n, 1));
    printf("  per text:");
    for (int t = 0; t * per_text < n; ++t) { double q = 0; int c = 0; for (int i = t * per_text; i < std::min(n, (t + 1) * per_text); ++i) { q += kls[i]; ++c; } printf(" %.4f", q / c); }
    printf("\n"); return 0;
}

#include "pipeline.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <omp.h>

// ---------------- Vismaya's Module: Parallel Image Denoising ----------------

// 3x3 Gaussian kernel:
// 1 2 1
// 2 4 2   divided by 16
// 1 2 1
//
// Border pixels are handled by clamping coordinates to the nearest valid pixel.

void seq_gaussian_3x3(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);

    const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            int sum = 0;

            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    sum += kernel[ky + 1][kx + 1] *
                           in.at_clamped(y + ky, x + kx);
                }
            }

            out.at(y, x) = static_cast<uint8_t>((sum + 8) / 16);
        }
    }
}

void omp_gaussian_3x3(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);

    const int kernel[3][3] = {
        {1, 2, 1},
        {2, 4, 2},
        {1, 2, 1}
    };

    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            int sum = 0;

            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    sum += kernel[ky + 1][kx + 1] *
                           in.at_clamped(y + ky, x + kx);
                }
            }

            out.at(y, x) = static_cast<uint8_t>((sum + 8) / 16);
        }
    }
}

void seq_median_3x3(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);

    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            std::array<uint8_t, 9> pixels;
            int index = 0;

            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    pixels[index++] = in.at_clamped(y + ky, x + kx);
                }
            }

            std::nth_element(pixels.begin(),
                             pixels.begin() + 4,
                             pixels.end());

            out.at(y, x) = pixels[4];
        }
    }
}

void omp_median_3x3(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);

    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            std::array<uint8_t, 9> pixels;
            int index = 0;

            for (int ky = -1; ky <= 1; ++ky) {
                for (int kx = -1; kx <= 1; ++kx) {
                    pixels[index++] = in.at_clamped(y + ky, x + kx);
                }
            }

            std::nth_element(pixels.begin(),
                             pixels.begin() + 4,
                             pixels.end());

            out.at(y, x) = pixels[4];
        }
    }
}

// ---------------- Sam's Module: Contrast Enhancement & Edge Detection ----------------

namespace {

constexpr size_t SAM_OMP_PIXEL_THRESHOLD = 16384; // Skip thread overhead below 128x128 pixels
constexpr uint64_t HIST_CLIP_FACTOR = 2;          // Limit background spike amplification (CLHE)
constexpr long SOBEL_EDGE_THRESHOLD = 180;        // Suppress weak noise gradients while keeping boundaries

// Build a 256-entry Contrast-Limited Histogram Equalization (CLHE) lookup table.
// Clipping tall histogram spikes (such as dark MRI air background) prevents noise blow-up
// while redistributing clipped counts across active intensities [b_min, b_max] preserves
// full [0, 255] dynamic range stretching for dark underexposed scans.
// Sequential over 256 bins because CDF accumulation has a loop-carried dependency.
void build_hist_eq_lut(const uint64_t raw_hist[256], size_t total_pixels, uint8_t lut[256]) {
    uint64_t hist[256];
    int b_min = 0;
    int b_max = 255;

    for (int b = 0; b < 256; ++b) {
        hist[b] = raw_hist[b];
    }
    while (b_min < 255 && hist[b_min] == 0) {
        ++b_min;
    }
    while (b_max > 0 && hist[b_max] == 0) {
        --b_max;
    }

    // Constant-intensity image (single active bin): identity mapping avoids division by zero.
    if (b_min >= b_max || total_pixels == 0) {
        for (int b = 0; b < 256; ++b) {
            lut[b] = static_cast<uint8_t>(b);
        }
        return;
    }

    const int active_bins = b_max - b_min + 1;
    const uint64_t clip_limit = std::max<uint64_t>(
        1, (HIST_CLIP_FACTOR * static_cast<uint64_t>(total_pixels)) / static_cast<uint64_t>(active_bins));

    uint64_t excess = 0;
    for (int b = b_min; b <= b_max; ++b) {
        if (hist[b] > clip_limit) {
            excess += hist[b] - clip_limit;
            hist[b] = clip_limit;
        }
    }

    const uint64_t redist_base = excess / static_cast<uint64_t>(active_bins);
    const uint64_t redist_rem = excess % static_cast<uint64_t>(active_bins);
    for (int b = b_min; b <= b_max; ++b) {
        hist[b] += redist_base + (static_cast<uint64_t>(b - b_min) < redist_rem ? 1ULL : 0ULL);
    }

    uint64_t cdf = 0;
    const uint64_t cdf_min = hist[b_min];
    for (int b = 0; b < 256; ++b) {
        cdf += hist[b];
        if (cdf == 0 || total_pixels <= cdf_min) {
            lut[b] = static_cast<uint8_t>(b);
        } else {
            double scaled = 255.0 * static_cast<double>(cdf - cdf_min) /
                            static_cast<double>(total_pixels - cdf_min);
            long mapped = std::lround(scaled);
            lut[b] = static_cast<uint8_t>(std::clamp(mapped, 0L, 255L));
        }
    }
}

// Compute thresholded 3x3 Sobel gradient magnitude at (y, x) with clamped borders.
inline uint8_t compute_sobel_pixel(const Image& in, int y, int x, long threshold) {
    const int p00 = in.at_clamped(y - 1, x - 1);
    const int p01 = in.at_clamped(y - 1, x);
    const int p02 = in.at_clamped(y - 1, x + 1);
    const int p10 = in.at_clamped(y, x - 1);
    const int p12 = in.at_clamped(y, x + 1);
    const int p20 = in.at_clamped(y + 1, x - 1);
    const int p21 = in.at_clamped(y + 1, x);
    const int p22 = in.at_clamped(y + 1, x + 1);

    const int gx = -p00 + p02 - 2 * p10 + 2 * p12 - p20 + p22;
    const int gy = -p00 - 2 * p01 - p02 + p20 + 2 * p21 + p22;

    const long mag = std::lround(std::sqrt(static_cast<double>(gx * gx + gy * gy)));
    if (mag < threshold) {
        return 0;
    }
    return static_cast<uint8_t>(std::clamp(mag, 0L, 255L));
}

} // namespace

void seq_hist_eq(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);
    const size_t n = in.num_pixels();

    uint64_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) {
        hist[in.data[i]]++;
    }

    uint8_t lut[256] = {0};
    build_hist_eq_lut(hist, n, lut);

    for (size_t i = 0; i < n; ++i) {
        out.data[i] = lut[in.data[i]];
    }
}

void omp_hist_eq(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);
    const size_t n = in.num_pixels();

    uint64_t hist[256] = {0};
    uint8_t lut[256] = {0};

    // Single parallel region avoids spawning two separate thread teams.
    #pragma omp parallel if(n >= SAM_OMP_PIXEL_THRESHOLD)
    {
        uint64_t local_hist[256] = {0};

        #pragma omp for schedule(static) nowait
        for (size_t i = 0; i < n; ++i) {
            local_hist[in.data[i]]++;
        }

        // Merge thread-private histograms without per-pixel atomic contention.
        #pragma omp critical
        {
            for (int b = 0; b < 256; ++b) {
                hist[b] += local_hist[b];
            }
        }

        // Wait for every thread's merge before building the global CDF/LUT.
        #pragma omp barrier

        #pragma omp single
        {
            build_hist_eq_lut(hist, n, lut);
        }

        #pragma omp for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            out.data[i] = lut[in.data[i]];
        }
    }
}

void seq_sobel(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);

    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            out.at(y, x) = compute_sobel_pixel(in, y, x, SOBEL_EDGE_THRESHOLD);
        }
    }
}

void omp_sobel(const Image& in, Image& out) {
    if (in.empty()) {
        out.release();
        return;
    }

    out.allocate(in.width, in.height);
    const size_t n = in.num_pixels();

    #pragma omp parallel for collapse(2) schedule(static) if(n >= SAM_OMP_PIXEL_THRESHOLD)
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            out.at(y, x) = compute_sobel_pixel(in, y, x, SOBEL_EDGE_THRESHOLD);
        }
    }
}

// ---------------- Hafiz's Module: Tumor Segmentation ----------------

namespace {

constexpr size_t HAFIZ_OMP_PIXEL_THRESHOLD = 16384; // Skip thread overhead below 128x128 pixels
constexpr int KMEANS_K = 3;
constexpr int KMEANS_MAX_ITERS = 25;
constexpr double KMEANS_CONV_EPS = 1e-3;
constexpr double SUB_OTSU_MIN_ETA = 0.70;  // Minimum separability to split bright bone/skull from tumor
constexpr double SUB_OTSU_MIN_GAP = 20.0;  // Minimum intensity gap between bright sub-clusters

// Compute Otsu's optimal threshold maximizing between-class variance within [lo, hi].
// Optionally outputs normalized separability eta = sigma_B^2 / sigma_T^2 in [0, 1].
int compute_otsu_range(const uint64_t hist[256], int lo, int hi, double* out_eta = nullptr) {
    uint64_t total = 0;
    double sum_all = 0.0;
    double sum_sq = 0.0;
    for (int i = lo; i <= hi; ++i) {
        total += hist[i];
        sum_all += static_cast<double>(i) * static_cast<double>(hist[i]);
        sum_sq += static_cast<double>(i) * static_cast<double>(i) * static_cast<double>(hist[i]);
    }

    if (total == 0) {
        if (out_eta) *out_eta = 0.0;
        return lo;
    }

    const double mean_all = sum_all / static_cast<double>(total);
    const double total_var = (sum_sq / static_cast<double>(total)) - mean_all * mean_all;

    double sum_b = 0.0;
    uint64_t w_b = 0;
    double max_between = -1.0;
    int best_t = lo;

    for (int t = lo; t < hi; ++t) {
        w_b += hist[t];
        if (w_b == 0) continue;
        const uint64_t w_f = total - w_b;
        if (w_f == 0) break;

        sum_b += static_cast<double>(t) * static_cast<double>(hist[t]);
        const double m_b = sum_b / static_cast<double>(w_b);
        const double m_f = (sum_all - sum_b) / static_cast<double>(w_f);
        const double diff = m_b - m_f;
        const double between = (static_cast<double>(w_b) / static_cast<double>(total)) *
                               (static_cast<double>(w_f) / static_cast<double>(total)) * diff * diff;
        if (between > max_between) {
            max_between = between;
            best_t = t;
        }
    }

    if (out_eta) {
        *out_eta = (total_var > 1e-9 && max_between > 0.0) ? (max_between / total_var) : 0.0;
    }
    return best_t;
}

// Derive background/tissue Otsu cutoff and deterministic initial K-Means centroids.
void init_otsu_kmeans(const uint64_t hist[256],
                      int& out_t_bg,
                      double cent[KMEANS_K],
                      bool& out_has_fg) {
    double eta_bg = 0.0;
    out_t_bg = compute_otsu_range(hist, 0, 255, &eta_bg);
    const int t_fg = compute_otsu_range(hist, out_t_bg + 1, 255);

    int fg_min = 255;
    int fg_max = 0;
    uint64_t tissue_px = 0;
    double s0 = 0.0, c0 = 0.0, s1 = 0.0, c1 = 0.0;

    for (int b = out_t_bg + 1; b < 256; ++b) {
        if (hist[b] > 0) {
            tissue_px += hist[b];
            if (b < fg_min) fg_min = b;
            if (b > fg_max) fg_max = b;
            if (b <= t_fg) {
                s0 += static_cast<double>(b) * static_cast<double>(hist[b]);
                c0 += static_cast<double>(hist[b]);
            } else {
                s1 += static_cast<double>(b) * static_cast<double>(hist[b]);
                c1 += static_cast<double>(hist[b]);
            }
        }
    }

    out_has_fg = (tissue_px > 0 && fg_min < fg_max && eta_bg > 1e-6);
    if (!out_has_fg) return;

    cent[0] = (c0 > 0.0) ? (s0 / c0) : static_cast<double>(fg_min);
    cent[1] = (c1 > 0.0) ? (s1 / c1) : static_cast<double>(t_fg);
    cent[2] = static_cast<double>(fg_max);
}

// Compute final tumor intensity threshold from converged K-Means centroids.
// If the brightest cluster still contains two well-separated modes (e.g., skull vs. tumor),
// refine the cutoff using Otsu thresholding inside that cluster.
int finalize_tumor_threshold(const uint64_t hist[256], const double cent[KMEANS_K]) {
    const int t_tumor = static_cast<int>(std::floor(0.5 * (cent[1] + cent[2])));
    if (t_tumor >= 254) return t_tumor;

    double eta_sub = 0.0;
    const int t_sub = compute_otsu_range(hist, t_tumor + 1, 255, &eta_sub);

    uint64_t sc0 = 0, sc1 = 0;
    double ss0 = 0.0, ss1 = 0.0;
    for (int b = t_tumor + 1; b <= t_sub; ++b) {
        sc0 += hist[b];
        ss0 += static_cast<double>(b) * static_cast<double>(hist[b]);
    }
    for (int b = t_sub + 1; b <= 255; ++b) {
        sc1 += hist[b];
        ss1 += static_cast<double>(b) * static_cast<double>(hist[b]);
    }

    const double sub_gap = (sc0 > 0 && sc1 > 0) ? (ss1 / sc1 - ss0 / sc0) : 0.0;
    return (eta_sub >= SUB_OTSU_MIN_ETA && sub_gap >= SUB_OTSU_MIN_GAP) ? t_sub : t_tumor;
}

// Assign one foreground pixel to its nearest centroid and accumulate integer cluster stats.
inline void assign_kmeans_pixel(uint8_t p,
                                const double cent[KMEANS_K],
                                uint64_t& sum0, uint64_t& sum1, uint64_t& sum2,
                                uint64_t& cnt0, uint64_t& cnt1, uint64_t& cnt2) {
    const double pf = static_cast<double>(p);
    const double d0 = std::abs(pf - cent[0]);
    const double d1 = std::abs(pf - cent[1]);
    const double d2 = std::abs(pf - cent[2]);

    if (d0 <= d1 && d0 <= d2) {
        sum0 += p;
        cnt0++;
    } else if (d1 <= d2) {
        sum1 += p;
        cnt1++;
    } else {
        sum2 += p;
        cnt2++;
    }
}

// Update K-Means centroids from cluster sums/counts; returns true when max shift < epsilon.
inline bool update_kmeans_centroids(double cent[KMEANS_K],
                                    uint64_t sum0, uint64_t sum1, uint64_t sum2,
                                    uint64_t cnt0, uint64_t cnt1, uint64_t cnt2) {
    const double nc0 = cnt0 > 0 ? static_cast<double>(sum0) / static_cast<double>(cnt0) : cent[0];
    const double nc1 = cnt1 > 0 ? static_cast<double>(sum1) / static_cast<double>(cnt1) : cent[1];
    const double nc2 = cnt2 > 0 ? static_cast<double>(sum2) / static_cast<double>(cnt2) : cent[2];

    const double shift = std::max({std::abs(nc0 - cent[0]),
                                   std::abs(nc1 - cent[1]),
                                   std::abs(nc2 - cent[2])});
    cent[0] = nc0;
    cent[1] = nc1;
    cent[2] = nc2;
    return shift < KMEANS_CONV_EPS;
}

} // namespace

double seq_tumor_segment(const Image& in, Image& out_mask) {
    if (in.empty()) {
        out_mask.release();
        return 0.0;
    }

    out_mask.allocate(in.width, in.height);
    const size_t n = in.num_pixels();

    uint64_t hist[256] = {0};
    for (size_t i = 0; i < n; ++i) {
        hist[in.data[i]]++;
    }

    int t_bg = 0;
    double cent[KMEANS_K] = {0.0, 0.0, 0.0};
    bool has_fg = false;
    init_otsu_kmeans(hist, t_bg, cent, has_fg);
    if (!has_fg) {
        return 0.0;
    }

    for (int iter = 0; iter < KMEANS_MAX_ITERS; ++iter) {
        uint64_t sum0 = 0, sum1 = 0, sum2 = 0;
        uint64_t cnt0 = 0, cnt1 = 0, cnt2 = 0;

        for (size_t i = 0; i < n; ++i) {
            const uint8_t p = in.data[i];
            if (p <= t_bg) continue;
            assign_kmeans_pixel(p, cent, sum0, sum1, sum2, cnt0, cnt1, cnt2);
        }

        if (update_kmeans_centroids(cent, sum0, sum1, sum2, cnt0, cnt1, cnt2)) break;
    }

    const int final_t = finalize_tumor_threshold(hist, cent);
    uint64_t tumor_px = 0;
    uint64_t tissue_px = 0;

    for (size_t i = 0; i < n; ++i) {
        const uint8_t p = in.data[i];
        if (p > t_bg) tissue_px++;
        if (p > final_t) {
            out_mask.data[i] = 255;
            tumor_px++;
        }
    }

    return tissue_px > 0 ? (100.0 * static_cast<double>(tumor_px) / static_cast<double>(tissue_px)) : 0.0;
}

double omp_tumor_segment(const Image& in, Image& out_mask) {
    if (in.empty()) {
        out_mask.release();
        return 0.0;
    }

    out_mask.allocate(in.width, in.height);
    const size_t n = in.num_pixels();

    uint64_t hist[256] = {0};
    int t_bg = 0;
    double cent[KMEANS_K] = {0.0, 0.0, 0.0};
    bool has_fg = false;
    bool converged = false;
    int final_t = 255;

    uint64_t sum0 = 0, sum1 = 0, sum2 = 0;
    uint64_t cnt0 = 0, cnt1 = 0, cnt2 = 0;
    uint64_t tumor_px = 0;
    uint64_t tissue_px = 0;

    // Single parallel team reuses thread-private histograms and OpenMP reductions across K-Means iterations.
    #pragma omp parallel if(n >= HAFIZ_OMP_PIXEL_THRESHOLD)
    {
        uint64_t local_hist[256] = {0};

        #pragma omp for schedule(static) nowait
        for (size_t i = 0; i < n; ++i) {
            local_hist[in.data[i]]++;
        }

        #pragma omp critical
        {
            for (int b = 0; b < 256; ++b) {
                hist[b] += local_hist[b];
            }
        }

        #pragma omp barrier

        #pragma omp single
        {
            init_otsu_kmeans(hist, t_bg, cent, has_fg);
        }

        if (has_fg) {
            for (int iter = 0; iter < KMEANS_MAX_ITERS; ++iter) {
                #pragma omp for reduction(+:sum0, sum1, sum2, cnt0, cnt1, cnt2) schedule(static)
                for (size_t i = 0; i < n; ++i) {
                    const uint8_t p = in.data[i];
                    if (p <= t_bg) continue;
                    assign_kmeans_pixel(p, cent, sum0, sum1, sum2, cnt0, cnt1, cnt2);
                }

                #pragma omp single
                {
                    converged = update_kmeans_centroids(cent, sum0, sum1, sum2, cnt0, cnt1, cnt2);
                    sum0 = sum1 = sum2 = 0;
                    cnt0 = cnt1 = cnt2 = 0;

                    if (converged || iter == KMEANS_MAX_ITERS - 1) {
                        final_t = finalize_tumor_threshold(hist, cent);
                    }
                }

                if (converged) break;
            }

            #pragma omp for reduction(+:tumor_px, tissue_px) schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const uint8_t p = in.data[i];
                if (p > t_bg) tissue_px++;
                if (p > final_t) {
                    out_mask.data[i] = 255;
                    tumor_px++;
                }
            }
        }
    }

    return tissue_px > 0 ? (100.0 * static_cast<double>(tumor_px) / static_cast<double>(tissue_px)) : 0.0;
}

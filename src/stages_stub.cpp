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

double seq_tumor_segment(const Image& in, Image& out_mask) {
    out_mask.allocate(in.width, in.height);
    long tumor_px = 0;
    long tissue_px = 0;

    for (size_t i = 0; i < in.num_pixels(); ++i) {
        if (in.data[i] > 40) tissue_px++;
        if (in.data[i] > 200) {
            out_mask.data[i] = 255;
            tumor_px++;
        }
    }

    return tissue_px > 0 ? (100.0 * tumor_px / tissue_px) : 0.0;
}

double omp_tumor_segment(const Image& in, Image& out_mask) {
    out_mask.allocate(in.width, in.height);
    long tumor_px = 0;
    long tissue_px = 0;
    const size_t n = in.num_pixels();

    #pragma omp parallel for reduction(+:tumor_px, tissue_px) schedule(static)
    for (size_t i = 0; i < n; ++i) {
        uint8_t p = in.data[i];
        if (p > 40) tissue_px++;
        if (p > 200) {
            out_mask.data[i] = 255;
            tumor_px++;
        }
    }

    return tissue_px > 0 ? (100.0 * tumor_px / tissue_px) : 0.0;
}

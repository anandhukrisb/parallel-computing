#include "pipeline.h"

#include <algorithm>
#include <array>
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

void seq_hist_eq(const Image& in, Image& out) {
    out = in; // TODO (Sam): 1-core Histogram Equalization
}

void omp_hist_eq(const Image& in, Image& out) {
    omp_gaussian_3x3(in, out); // TODO (Sam): OpenMP Histogram Equalization
}

void seq_sobel(const Image& in, Image& out) {
    out = in; // TODO (Sam): 1-core Sobel edge detection
}

void omp_sobel(const Image& in, Image& out) {
    omp_gaussian_3x3(in, out); // TODO (Sam): OpenMP Sobel edge detection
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

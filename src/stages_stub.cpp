#include "pipeline.h"
#include <algorithm>
#include <omp.h>

// Temporary placeholder implementations so the project compiles and runs on Day 1.
// Vismaya, Sam, and Hafiz will replace their respective functions on Days 2-3.

// --- Vismaya's Placeholders ---
void seq_gaussian_3x3(const Image& in, Image& out) {
    out = in; // TODO (Vismaya): 1-core 3x3 Gaussian filter
}

void omp_gaussian_3x3(const Image& in, Image& out) {
    out.allocate(in.width, in.height);
    #pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < in.height; ++y) {
        for (int x = 0; x < in.width; ++x) {
            out.at(y, x) = in.at(y, x); // TODO (Vismaya): OpenMP 3x3 Gaussian
        }
    }
}

void seq_median_3x3(const Image& in, Image& out) {
    out = in; // TODO (Vismaya): 1-core 3x3 Median filter
}

void omp_median_3x3(const Image& in, Image& out) {
    omp_gaussian_3x3(in, out); // TODO (Vismaya): OpenMP 3x3 Median
}

// --- Sam's Placeholders ---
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

// --- Hafiz's Placeholders ---
double seq_tumor_segment(const Image& in, Image& out_mask) {
    out_mask.allocate(in.width, in.height);
    // Simple placeholder threshold > 200 to demonstrate end-to-end flow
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

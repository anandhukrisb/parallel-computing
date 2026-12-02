#pragma once

#include "image.h"

// Accuracy comparison result between 1-core (seq) and multi-core (omp)
struct AccuracyReport {
    int max_pixel_diff = 0;
    double mean_abs_error = 0.0;
    double psnr_db = 0.0;
    bool passed = false;
};

// --- Anandhu's Core Utilities (implemented in src/image_io.cpp) ---
Image generate_phantom_mri(int width = 512, int height = 512, unsigned int seed = 42);
AccuracyReport verify_accuracy(const Image& seq_out, const Image& omp_out, int allowed_diff = 1);

// --- Vismaya's Module: Parallel Denoising ---
void seq_gaussian_3x3(const Image& in, Image& out);
void omp_gaussian_3x3(const Image& in, Image& out);
void seq_median_3x3(const Image& in, Image& out);
void omp_median_3x3(const Image& in, Image& out);

// --- Sam's Module: Contrast Enhancement & Edge Detection ---
void seq_hist_eq(const Image& in, Image& out);
void omp_hist_eq(const Image& in, Image& out);
void seq_sobel(const Image& in, Image& out);
void omp_sobel(const Image& in, Image& out);

// --- Hafiz's Module: Tumor Segmentation (returns Tumor Area %) ---
double seq_tumor_segment(const Image& in, Image& out_mask);
double omp_tumor_segment(const Image& in, Image& out_mask);

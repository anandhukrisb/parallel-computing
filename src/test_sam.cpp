#include "image.h"
#include "pipeline.h"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <omp.h>

namespace {

Image make_constant_image(int width, int height, uint8_t value) {
    Image img(width, height);
    std::fill(img.data, img.data + img.num_pixels(), value);
    return img;
}

Image make_dark_synthetic_mri(int width, int height) {
    Image img = generate_phantom_mri(width, height, 77);
    // Compress intensities into a very dark [4, 45] range to simulate underexposed MRI.
    for (size_t i = 0; i < img.num_pixels(); ++i) {
        img.data[i] = static_cast<uint8_t>(4 + (img.data[i] * 41) / 255);
    }
    return img;
}

bool check_constant_value(const Image& img, uint8_t expected) {
    for (size_t i = 0; i < img.num_pixels(); ++i) {
        if (img.data[i] != expected) return false;
    }
    return true;
}

void intensity_stats(const Image& img, uint8_t& out_min, uint8_t& out_max, double& out_mean) {
    out_min = 255;
    out_max = 0;
    double sum = 0.0;
    for (size_t i = 0; i < img.num_pixels(); ++i) {
        uint8_t v = img.data[i];
        if (v < out_min) out_min = v;
        if (v > out_max) out_max = v;
        sum += v;
    }
    out_mean = img.empty() ? 0.0 : sum / static_cast<double>(img.num_pixels());
}

} // namespace

int main() {
    bool all_passed = true;
    const int thread_counts[] = {1, 2, 4, 8, 16};

    std::cout << "\n--- Sam's Contrast & Edge Detection Verification ---\n";

    // 1. Phantom MRI (512x512) after Vismaya's Gaussian denoising
    Image phantom = generate_phantom_mri(512, 512, 42);
    Image denoised;
    seq_gaussian_3x3(phantom, denoised);
    const Image denoised_backup = denoised; // Verify input preservation

    Image seq_he, seq_edges;
    seq_hist_eq(denoised, seq_he);
    seq_sobel(seq_he, seq_edges);

    const bool dims_ok = (seq_he.width == denoised.width && seq_he.height == denoised.height) &&
                         (seq_edges.width == denoised.width && seq_edges.height == denoised.height);
    const bool input_preserved = verify_accuracy(denoised_backup, denoised, 0).passed;

    uint8_t edge_min = 0, edge_max = 0;
    double edge_mean = 0.0;
    intensity_stats(seq_edges, edge_min, edge_max, edge_mean);
    const bool edges_valid = (edge_min == 0 && edge_max > 0);

    std::cout << "Dimensions preserved   : " << (dims_ok ? "PASSED" : "FAILED") << "\n";
    std::cout << "Input image preserved  : " << (input_preserved ? "PASSED" : "FAILED") << "\n";
    std::cout << "Sobel edge map valid   : " << (edges_valid ? "PASSED" : "FAILED")
              << " (min=" << int(edge_min) << ", max=" << int(edge_max)
              << ", mean=" << edge_mean << ")\n";

    all_passed = all_passed && dims_ok && input_preserved && edges_valid;

    // 2. Compare sequential vs OpenMP across 1, 2, 4, 8, 16 threads
    for (int t : thread_counts) {
        omp_set_num_threads(t);
        Image omp_he, omp_edges;
        omp_hist_eq(denoised, omp_he);
        omp_sobel(omp_he, omp_edges);

        AccuracyReport he_rep = verify_accuracy(seq_he, omp_he, 0);
        AccuracyReport sobel_rep = verify_accuracy(seq_edges, omp_edges, 0);

        std::cout << "Threads=" << t
                  << " | HistEq diff=" << he_rep.max_pixel_diff
                  << " (" << (he_rep.passed ? "PASSED" : "FAILED") << ")"
                  << " | Sobel diff=" << sobel_rep.max_pixel_diff
                  << " (" << (sobel_rep.passed ? "PASSED" : "FAILED") << ")\n";

        all_passed = all_passed && he_rep.passed && sobel_rep.passed;
    }

    // 3. Dark low-contrast MRI test
    Image dark = make_dark_synthetic_mri(512, 512);
    uint8_t dark_min = 0, dark_max = 0, bright_min = 0, bright_max = 0;
    double dark_mean = 0.0, bright_mean = 0.0;
    intensity_stats(dark, dark_min, dark_max, dark_mean);

    Image dark_seq_he, dark_omp_he;
    omp_set_num_threads(8);
    seq_hist_eq(dark, dark_seq_he);
    omp_hist_eq(dark, dark_omp_he);
    intensity_stats(dark_seq_he, bright_min, bright_max, bright_mean);

    const bool dark_enhanced = (bright_max - bright_min) > (dark_max - dark_min) &&
                               (bright_mean > dark_mean);
    const bool dark_match = verify_accuracy(dark_seq_he, dark_omp_he, 0).passed;

    std::cout << "Dark MRI enhanced      : " << (dark_enhanced && dark_match ? "PASSED" : "FAILED")
              << " (range [" << int(dark_min) << "," << int(dark_max) << "] -> ["
              << int(bright_min) << "," << int(bright_max) << "], mean "
              << dark_mean << " -> " << bright_mean << ")\n";

    all_passed = all_passed && dark_enhanced && dark_match;

    // 4. Constant-intensity image edge case
    Image flat = make_constant_image(256, 256, 75);
    Image flat_seq_he, flat_omp_he, flat_seq_sobel, flat_omp_sobel;
    seq_hist_eq(flat, flat_seq_he);
    omp_hist_eq(flat, flat_omp_he);
    seq_sobel(flat, flat_seq_sobel);
    omp_sobel(flat, flat_omp_sobel);

    const bool flat_ok = check_constant_value(flat_seq_he, 75) &&
                         check_constant_value(flat_omp_he, 75) &&
                         check_constant_value(flat_seq_sobel, 0) &&
                         check_constant_value(flat_omp_sobel, 0);

    std::cout << "Constant image test    : " << (flat_ok ? "PASSED" : "FAILED") << "\n";
    all_passed = all_passed && flat_ok;

    // 5. Small image (below OpenMP threshold) and boundary safety (1x1 and 64x64)
    Image tiny_1x1 = make_constant_image(1, 1, 120);
    Image tiny_he, tiny_sobel;
    omp_hist_eq(tiny_1x1, tiny_he);
    omp_sobel(tiny_1x1, tiny_sobel);
    const bool tiny_ok = (tiny_he.width == 1 && tiny_he.height == 1 && tiny_he.at(0, 0) == 120) &&
                         (tiny_sobel.width == 1 && tiny_sobel.height == 1 && tiny_sobel.at(0, 0) == 0);

    Image small_img = make_dark_synthetic_mri(64, 64);
    Image small_seq_he, small_omp_he, small_seq_s, small_omp_s;
    seq_hist_eq(small_img, small_seq_he);
    omp_hist_eq(small_img, small_omp_he);
    seq_sobel(small_seq_he, small_seq_s);
    omp_sobel(small_omp_he, small_omp_s);

    const bool small_ok = tiny_ok &&
                          verify_accuracy(small_seq_he, small_omp_he, 0).passed &&
                          verify_accuracy(small_seq_s, small_omp_s, 0).passed;
    std::cout << "Small/1x1 boundary     : " << (small_ok ? "PASSED" : "FAILED") << "\n";
    all_passed = all_passed && small_ok;

    // 6. Empty image edge case
    Image empty_in, empty_out_he, empty_out_sobel;
    omp_hist_eq(empty_in, empty_out_he);
    omp_sobel(empty_in, empty_out_sobel);
    const bool empty_ok = empty_out_he.empty() && empty_out_sobel.empty();
    std::cout << "Empty image handling   : " << (empty_ok ? "PASSED" : "FAILED") << "\n";
    all_passed = all_passed && empty_ok;

    std::cout << "Overall Verification   : " << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}

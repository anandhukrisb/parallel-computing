#include "image.h"
#include "pipeline.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <omp.h>
#include <random>

namespace {

Image make_constant_image(int width, int height, uint8_t value) {
    Image img(width, height);
    std::fill(img.data, img.data + img.num_pixels(), value);
    return img;
}

Image make_skull_stripped_mri(int width, int height, unsigned int seed) {
    Image img(width, height);
    const double cx = width * 0.5;
    const double cy = height * 0.5;
    const double brain_r = std::min(width, height) * 0.35;
    const double tx = cx + width * 0.12;
    const double ty = cy - height * 0.08;
    const double tumor_r = std::min(width, height) * 0.075;

    std::mt19937 rng(seed);
    std::normal_distribution<double> noise(0.0, 10.0);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const double dc = std::hypot(x - cx, y - cy);
            const double dt = std::hypot(x - tx, y - ty);
            double val = 10.0;
            if (dc <= brain_r) {
                val = (dt <= tumor_r) ? 230.0 : 95.0;
            }
            val += noise(rng);
            img.at(y, x) = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
        }
    }
    return img;
}

bool is_binary_mask(const Image& mask) {
    for (size_t i = 0; i < mask.num_pixels(); ++i) {
        if (mask.data[i] != 0 && mask.data[i] != 255) {
            return false;
        }
    }
    return true;
}

bool check_constant_value(const Image& img, uint8_t expected) {
    for (size_t i = 0; i < img.num_pixels(); ++i) {
        if (img.data[i] != expected) return false;
    }
    return true;
}

} // namespace

int main() {
    bool all_passed = true;
    const int thread_counts[] = {1, 2, 4, 8, 16};

    std::cout << "\n--- Hafiz's Otsu + K-Means Tumor Segmentation Verification ---\n";

    // 1. Standard 512x512 Phantom MRI through Denoise -> HistEq -> Segmentation
    Image phantom = generate_phantom_mri(512, 512, 42);
    Image denoised, contrasted;
    seq_gaussian_3x3(phantom, denoised);
    seq_hist_eq(denoised, contrasted);
    const Image contrasted_backup = contrasted;

    Image seq_mask;
    const double seq_pct = seq_tumor_segment(contrasted, seq_mask);

    const bool dims_ok = (seq_mask.width == contrasted.width && seq_mask.height == contrasted.height);
    const bool input_preserved = verify_accuracy(contrasted_backup, contrasted, 0).passed;
    const bool binary_ok = is_binary_mask(seq_mask);
    const bool pct_valid = (seq_pct > 1.0 && seq_pct < 10.0);

    std::cout << "Dimensions preserved   : " << (dims_ok ? "PASSED" : "FAILED") << "\n";
    std::cout << "Input image preserved  : " << (input_preserved ? "PASSED" : "FAILED") << "\n";
    std::cout << "Binary mask (0/255)    : " << (binary_ok ? "PASSED" : "FAILED") << "\n";
    std::cout << "Phantom Tumor Area %   : " << seq_pct << "% (" << (pct_valid ? "PASSED" : "FAILED") << ")\n";

    all_passed = all_passed && dims_ok && input_preserved && binary_ok && pct_valid;

    // 2. Compare sequential vs OpenMP across 1, 2, 4, 8, 16 threads
    for (int t : thread_counts) {
        omp_set_num_threads(t);
        Image omp_mask;
        const double omp_pct = omp_tumor_segment(contrasted, omp_mask);
        const AccuracyReport rep = verify_accuracy(seq_mask, omp_mask, 0);
        const bool pct_match = std::abs(seq_pct - omp_pct) < 1e-12;
        const bool ok = rep.passed && pct_match;

        std::cout << "Threads=" << t
                  << " | MaxDiff=" << rep.max_pixel_diff
                  << " | OMP Tumor %=" << omp_pct << "%"
                  << " (" << (ok ? "PASSED" : "FAILED") << ")\n";

        all_passed = all_passed && ok;
    }

    // 3. Skull-stripped noisy MRI test
    Image ss = make_skull_stripped_mri(512, 512, 99);
    Image ss_d, ss_c, ss_seq_m, ss_omp_m;
    seq_gaussian_3x3(ss, ss_d);
    seq_hist_eq(ss_d, ss_c);
    omp_set_num_threads(8);
    const double ss_seq_pct = seq_tumor_segment(ss_c, ss_seq_m);
    const double ss_omp_pct = omp_tumor_segment(ss_c, ss_omp_m);
    const bool ss_ok = (ss_seq_pct > 2.0 && ss_seq_pct < 8.0) &&
                       verify_accuracy(ss_seq_m, ss_omp_m, 0).passed &&
                       std::abs(ss_seq_pct - ss_omp_pct) < 1e-12;
    std::cout << "Skull-stripped MRI     : " << (ss_ok ? "PASSED" : "FAILED")
              << " (Tumor %=" << ss_seq_pct << "%)\n";
    all_passed = all_passed && ss_ok;

    // 4. Constant-intensity image edge case (no tumor, 0%)
    Image flat = make_constant_image(256, 256, 75);
    Image flat_seq_m, flat_omp_m;
    const double flat_seq_pct = seq_tumor_segment(flat, flat_seq_m);
    const double flat_omp_pct = omp_tumor_segment(flat, flat_omp_m);
    const bool flat_ok = (flat_seq_pct == 0.0 && flat_omp_pct == 0.0) &&
                         check_constant_value(flat_seq_m, 0) &&
                         check_constant_value(flat_omp_m, 0);
    std::cout << "Constant image test    : " << (flat_ok ? "PASSED" : "FAILED") << "\n";
    all_passed = all_passed && flat_ok;

    // 5. Small/non-square images (1x1 below OpenMP threshold and 320x240)
    Image tiny_1x1 = make_constant_image(1, 1, 120);
    Image tiny_seq_m, tiny_omp_m;
    const double tiny_seq_pct = seq_tumor_segment(tiny_1x1, tiny_seq_m);
    const double tiny_omp_pct = omp_tumor_segment(tiny_1x1, tiny_omp_m);
    const bool tiny_ok = (tiny_seq_pct == 0.0 && tiny_omp_pct == 0.0) &&
                         (tiny_omp_m.width == 1 && tiny_omp_m.height == 1 && tiny_omp_m.at(0, 0) == 0);

    Image rect = generate_phantom_mri(320, 240, 17);
    Image rect_d, rect_c, rect_seq_m, rect_omp_m;
    seq_gaussian_3x3(rect, rect_d);
    seq_hist_eq(rect_d, rect_c);
    const double rect_seq_pct = seq_tumor_segment(rect_c, rect_seq_m);
    const double rect_omp_pct = omp_tumor_segment(rect_c, rect_omp_m);
    const bool rect_ok = tiny_ok &&
                         verify_accuracy(rect_seq_m, rect_omp_m, 0).passed &&
                         std::abs(rect_seq_pct - rect_omp_pct) < 1e-12;
    std::cout << "Small/320x240 boundary : " << (rect_ok ? "PASSED" : "FAILED") << "\n";
    all_passed = all_passed && rect_ok;

    // 6. Empty image edge case
    Image empty_in, empty_seq_m, empty_omp_m;
    const double empty_seq_pct = seq_tumor_segment(empty_in, empty_seq_m);
    const double empty_omp_pct = omp_tumor_segment(empty_in, empty_omp_m);
    const bool empty_ok = (empty_seq_pct == 0.0 && empty_omp_pct == 0.0) &&
                          empty_seq_m.empty() && empty_omp_m.empty();
    std::cout << "Empty image handling   : " << (empty_ok ? "PASSED" : "FAILED") << "\n";
    all_passed = all_passed && empty_ok;

    std::cout << "Overall Verification   : " << (all_passed ? "PASSED" : "FAILED") << "\n";
    return all_passed ? 0 : 1;
}

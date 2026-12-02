
#include "image.h"
#include "pipeline.h"

#include <iostream>
#include <omp.h>

int main() {
    omp_set_num_threads(8);

    Image input = generate_phantom_mri(512, 512, 42);

    Image seq_gaussian, omp_gaussian;
    Image seq_median, omp_median;

    seq_gaussian_3x3(input, seq_gaussian);
    omp_gaussian_3x3(input, omp_gaussian);

    AccuracyReport gaussian_check =
        verify_accuracy(seq_gaussian, omp_gaussian, 0);

    seq_median_3x3(input, seq_median);
    omp_median_3x3(input, omp_median);

    AccuracyReport median_check =
        verify_accuracy(seq_median, omp_median, 0);

    std::cout << "\n--- Vismaya's Noise Cleaner Verification ---\n";

    std::cout << "Gaussian Max Difference: "
              << gaussian_check.max_pixel_diff << "\n";

    std::cout << "Gaussian Status: "
              << (gaussian_check.passed ? "PASSED" : "FAILED") << "\n";

    std::cout << "Median Max Difference: "
              << median_check.max_pixel_diff << "\n";

    std::cout << "Median Status: "
              << (median_check.passed ? "PASSED" : "FAILED") << "\n";

    return (gaussian_check.passed && median_check.passed) ? 0 : 1;
}

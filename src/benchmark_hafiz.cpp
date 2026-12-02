#include "image.h"
#include "pipeline.h"

#include <iomanip>
#include <iostream>
#include <omp.h>

const int REPEATS = 30;

double benchmark_segment_seq(const Image& input, double& out_pct) {
    Image mask;
    for (int i = 0; i < 2; ++i)
        out_pct = seq_tumor_segment(input, mask);

    double start = omp_get_wtime();
    for (int i = 0; i < REPEATS; ++i)
        out_pct = seq_tumor_segment(input, mask);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

double benchmark_segment_omp(const Image& input, int threads, double& out_pct) {
    Image mask;
    omp_set_num_threads(threads);

    for (int i = 0; i < 2; ++i)
        out_pct = omp_tumor_segment(input, mask);

    double start = omp_get_wtime();
    for (int i = 0; i < REPEATS; ++i)
        out_pct = omp_tumor_segment(input, mask);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

void run_suite(int size) {
    Image phantom = generate_phantom_mri(size, size, 42);
    Image denoised, contrasted;
    seq_gaussian_3x3(phantom, denoised);
    seq_hist_eq(denoised, contrasted);

    const int thread_counts[] = {1, 2, 4, 8, 16};
    double seq_pct = 0.0;
    double seq_ms = benchmark_segment_seq(contrasted, seq_pct);

    std::cout << "\n--- IMAGE SIZE: " << size << " x " << size
              << " (Tumor Area = " << std::fixed << std::setprecision(4) << seq_pct << "%) ---\n";
    std::cout << "Sequential Time: " << seq_ms << " ms\n\n";

    std::cout << std::left
              << std::setw(10) << "Threads"
              << std::setw(16) << "Time (ms)"
              << std::setw(14) << "Speedup"
              << "Efficiency (%)\n";

    for (int threads : thread_counts) {
        double omp_pct = 0.0;
        double parallel_ms = benchmark_segment_omp(contrasted, threads, omp_pct);
        double speedup = seq_ms / parallel_ms;
        double efficiency = (speedup / threads) * 100.0;

        std::cout << std::setw(10) << threads
                  << std::setw(16) << parallel_ms
                  << std::setw(14) << (std::to_string(speedup).substr(0, 5) + "x")
                  << efficiency << "%\n";
    }
}

int main() {
    omp_set_dynamic(0);

    std::cout << "\n===== HAFIZ'S OTSU + K-MEANS TUMOR SEGMENTATION PERFORMANCE =====\n";
    std::cout << "Average of " << REPEATS << " executions per configuration\n";

    run_suite(512);
    run_suite(2048);

    std::cout << "\n===== BENCHMARK COMPLETED =====\n";
    return 0;
}

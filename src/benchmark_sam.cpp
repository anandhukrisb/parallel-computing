#include "image.h"
#include "pipeline.h"

#include <iomanip>
#include <iostream>
#include <omp.h>

const int REPEATS = 30;

double benchmark_hist_seq(const Image& input) {
    Image output;

    for (int i = 0; i < 2; ++i)
        seq_hist_eq(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; ++i)
        seq_hist_eq(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

double benchmark_hist_omp(const Image& input, int threads) {
    Image output;
    omp_set_num_threads(threads);

    for (int i = 0; i < 2; ++i)
        omp_hist_eq(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; ++i)
        omp_hist_eq(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

double benchmark_sobel_seq(const Image& input) {
    Image output;

    for (int i = 0; i < 2; ++i)
        seq_sobel(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; ++i)
        seq_sobel(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

double benchmark_sobel_omp(const Image& input, int threads) {
    Image output;
    omp_set_num_threads(threads);

    for (int i = 0; i < 2; ++i)
        omp_sobel(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; ++i)
        omp_sobel(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

int main() {
    omp_set_dynamic(0);

    Image phantom = generate_phantom_mri(512, 512, 42);
    Image denoised, contrasted;
    seq_gaussian_3x3(phantom, denoised);
    seq_hist_eq(denoised, contrasted);

    const int thread_counts[] = {1, 2, 4, 8, 16};

    double hist_seq = benchmark_hist_seq(denoised);
    double sobel_seq = benchmark_sobel_seq(contrasted);

    std::cout << "\n===== SAM'S HISTOGRAM & SOBEL PERFORMANCE =====\n";
    std::cout << "Image Size: 512 x 512\n";
    std::cout << "Average of " << REPEATS << " executions\n";

    std::cout << "\n--- HISTOGRAM EQUALIZATION ---\n";
    std::cout << "Sequential Time: " << hist_seq << " ms\n\n";

    std::cout << std::left
              << std::setw(12) << "Threads"
              << std::setw(18) << "Time (ms)"
              << "Speedup\n";

    for (int threads : thread_counts) {
        double parallel_time = benchmark_hist_omp(denoised, threads);
        std::cout << std::setw(12) << threads
                  << std::setw(18) << parallel_time
                  << hist_seq / parallel_time << "x\n";
    }

    std::cout << "\n--- SOBEL EDGE DETECTION ---\n";
    std::cout << "Sequential Time: " << sobel_seq << " ms\n\n";

    std::cout << std::left
              << std::setw(12) << "Threads"
              << std::setw(18) << "Time (ms)"
              << "Speedup\n";

    for (int threads : thread_counts) {
        double parallel_time = benchmark_sobel_omp(contrasted, threads);
        std::cout << std::setw(12) << threads
                  << std::setw(18) << parallel_time
                  << sobel_seq / parallel_time << "x\n";
    }

    std::cout << "\n===== BENCHMARK COMPLETED =====\n";
    return 0;
}

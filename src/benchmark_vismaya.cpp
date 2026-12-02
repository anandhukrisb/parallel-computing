
#include "image.h"
#include "pipeline.h"

#include <iostream>
#include <iomanip>
#include <omp.h>

const int REPEATS = 30;

double benchmark_gaussian_seq(const Image& input) {
    Image output;

    for (int i = 0; i < 2; i++)
        seq_gaussian_3x3(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; i++)
        seq_gaussian_3x3(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

double benchmark_gaussian_omp(const Image& input, int threads) {
    Image output;
    omp_set_num_threads(threads);

    for (int i = 0; i < 2; i++)
        omp_gaussian_3x3(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; i++)
        omp_gaussian_3x3(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

double benchmark_median_seq(const Image& input) {
    Image output;

    for (int i = 0; i < 2; i++)
        seq_median_3x3(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; i++)
        seq_median_3x3(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

double benchmark_median_omp(const Image& input, int threads) {
    Image output;
    omp_set_num_threads(threads);

    for (int i = 0; i < 2; i++)
        omp_median_3x3(input, output);

    double start = omp_get_wtime();

    for (int i = 0; i < REPEATS; i++)
        omp_median_3x3(input, output);

    return (omp_get_wtime() - start) * 1000.0 / REPEATS;
}

int main() {
    omp_set_dynamic(0);

    Image input = generate_phantom_mri(512, 512, 42);

    const int thread_counts[] = {1, 2, 4, 8};

    double gaussian_seq = benchmark_gaussian_seq(input);
    double median_seq = benchmark_median_seq(input);

    std::cout << "\n===== VISMAYA'S NOISE CLEANER PERFORMANCE =====\n";
    std::cout << "Image Size: 512 x 512\n";
    std::cout << "Average of " << REPEATS << " executions\n";

    std::cout << "\n--- GAUSSIAN 3x3 FILTER ---\n";
    std::cout << "Sequential Time: " << gaussian_seq << " ms\n\n";

    std::cout << std::left
              << std::setw(12) << "Threads"
              << std::setw(18) << "Time (ms)"
              << "Speedup\n";

    for (int threads : thread_counts) {
        double parallel_time = benchmark_gaussian_omp(input, threads);

        std::cout << std::setw(12) << threads
                  << std::setw(18) << parallel_time
                  << gaussian_seq / parallel_time << "x\n";
    }

    std::cout << "\n--- MEDIAN 3x3 FILTER ---\n";
    std::cout << "Sequential Time: " << median_seq << " ms\n\n";

    std::cout << std::left
              << std::setw(12) << "Threads"
              << std::setw(18) << "Time (ms)"
              << "Speedup\n";

    for (int threads : thread_counts) {
        double parallel_time = benchmark_median_omp(input, threads);

        std::cout << std::setw(12) << threads
                  << std::setw(18) << parallel_time
                  << median_seq / parallel_time << "x\n";
    }

    std::cout << "\n===== BENCHMARK COMPLETED =====\n";

    return 0;
}

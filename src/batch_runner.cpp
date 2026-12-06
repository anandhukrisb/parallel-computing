
#include "image.h"
#include "pipeline.h"

#include <iostream>
#include <vector>
#include <string>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <omp.h>

using namespace std;
namespace fs = std::filesystem;

void process_image(const Image& input) {
    Image denoised, contrasted, edges, mask;

    omp_gaussian_3x3(input, denoised);
    omp_hist_eq(denoised, contrasted);
    omp_sobel(contrasted, edges);
    omp_tumor_segment(contrasted, mask);
}

bool verify_image(const Image& input) {
    Image seq_d, seq_c, seq_e, seq_mask;
    Image omp_d, omp_c, omp_e, omp_mask;

    // Sequential processing
    seq_gaussian_3x3(input, seq_d);
    seq_hist_eq(seq_d, seq_c);
    seq_sobel(seq_c, seq_e);
    seq_tumor_segment(seq_c, seq_mask);

    // OpenMP processing
    omp_gaussian_3x3(input, omp_d);
    omp_hist_eq(omp_d, omp_c);
    omp_sobel(omp_c, omp_e);
    omp_tumor_segment(omp_c, omp_mask);

    // Compare final output masks
    AccuracyReport result = verify_accuracy(seq_mask, omp_mask, 1);

    return result.passed;
}


int main() {
    const string folder = "data/mri_batch";

    cout << "=== Parallel MRI Batch Benchmark Runner ===" << endl;
    cout << "[1/4] Scanning folder: " << folder << "..." << endl;

    if (!fs::exists(folder) || !fs::is_directory(folder)) {
        cerr << "Error: Folder '" << folder << "' does not exist.\n"
             << "Put .pgm MRI slices inside '" << folder << "' and re-run ./batch_runner." << endl;
        return 1;
    }

    vector<string> paths;
    for (const auto& entry : fs::recursive_directory_iterator(folder)) {
        if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
            paths.push_back(entry.path().string());
        }
    }

    sort(paths.begin(), paths.end());
    cout << "Found " << paths.size() << " PGM image(s)." << endl;

    if (paths.empty()) {
        cerr << "Error: No .pgm images found in '" << folder << "'!" << endl;
        return 1;
    }

    // 2. Load images before benchmarking
    cout << "[2/4] Loading images into memory..." << endl;
    vector<Image> images(paths.size());
    const size_t load_step = max<size_t>(1, paths.size() / 5);

    for (size_t i = 0; i < paths.size(); i++) {
        if (!load_pgm(paths[i], images[i])) {
            cerr << "Failed to load: " << paths[i] << endl;
            return 1;
        }
        if ((i + 1) % load_step == 0 || i + 1 == paths.size()) {
            cout << "  Loaded " << (i + 1) << " / " << paths.size() << " images" << endl;
        }
    }

    // Prevent nested OpenMP parallel teams
    omp_set_dynamic(0);
    omp_set_max_active_levels(1);

    int thread_counts[] = {1, 2, 4, 8, 16};
    omp_sched_t schedules[] = {
        omp_sched_static,
        omp_sched_dynamic,
        omp_sched_guided
    };

    string names[] = {"static", "dynamic", "guided"};

    ofstream csv("data/batch_results.csv");
    if (!csv) {
        cerr << "Error: Could not open data/batch_results.csv for writing." << endl;
        return 1;
    }
    csv << "Schedule,Threads,Time_ms,Speedup,Efficiency\n";

    // 3. Test each scheduling method
    cout << "\n[3/4] Running schedule benchmarks (3 schedules x 5 thread counts x 3 repeats)..." << endl;
    for (int s = 0; s < 3; s++) {
        double baseline = 0.0;
        cout << "\n--- Schedule: " << names[s] << " ---" << endl;

        for (int t = 0; t < 5; t++) {
            int threads = thread_counts[t];

            omp_set_num_threads(threads);
            omp_set_schedule(schedules[s], 1);

            double total_time = 0.0;

            for (int repeat = 0; repeat < 3; repeat++) {
                cout << "  Running " << names[s] << " | Threads: " << threads
                     << " | Pass " << (repeat + 1) << "/3..." << flush;

                double start = omp_get_wtime();

                #pragma omp parallel for schedule(runtime)
                for (int i = 0; i < (int)images.size(); i++) {
                    process_image(images[i]);
                }

                double pass_ms = (omp_get_wtime() - start) * 1000.0;
                total_time += pass_ms;
                cout << " (" << pass_ms << " ms)" << endl;
            }

            double avg_time = total_time / 3.0;
            if (threads == 1) {
                baseline = avg_time;
            }

            double speedup = baseline / avg_time;
            double efficiency = speedup / threads;

            cout << "  => Summary: " << names[s]
                 << " | Threads: " << threads
                 << " | Avg: " << avg_time << " ms"
                 << " | Speedup: " << speedup << "x"
                 << " | Efficiency: " << (efficiency * 100.0) << "%" << endl;

            csv << names[s] << ","
                << threads << ","
                << avg_time << ","
                << speedup << ","
                << efficiency << "\n";
            csv.flush();
        }
    }

    // 4. Verify all images
    cout << "\n[4/4] Verifying 1-core vs OpenMP accuracy for all " << images.size() << " images..." << endl;
    int passed = 0;
    const size_t verify_step = max<size_t>(1, images.size() / 5);

    for (size_t i = 0; i < images.size(); i++) {
        if (verify_image(images[i])) {
            passed++;
        }
        if ((i + 1) % verify_step == 0 || i + 1 == images.size()) {
            cout << "  Verified " << (i + 1) << " / " << images.size()
                 << " (passed: " << passed << ")" << endl;
        }
    }

    cout << "\n--- Accuracy Verification ---\n"
         << "Total Images : " << images.size() << "\n"
         << "Passed       : " << passed << "\n"
         << "Failed       : " << images.size() - passed << "\n"
         << "Status       : "
         << (passed == (int)images.size() ? "PASSED" : "FAILED")
         << endl;
    csv.close();

    cout << "\nBenchmark completed!" << endl;
    cout << "Results saved to data/batch_results.csv" << endl;

    return 0;
}

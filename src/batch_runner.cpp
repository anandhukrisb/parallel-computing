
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
    vector<string> paths;
    string folder = "data/mri_batch";

    // 1. Find all PGM images
    for (const auto& entry : fs::recursive_directory_iterator(folder)) {
        if (entry.is_regular_file() &&
            entry.path().extension() == ".pgm") {
            paths.push_back(entry.path().string());
        }
    }

    sort(paths.begin(), paths.end());

    cout << "Total MRI images: " << paths.size() << endl;

    if (paths.empty()) {
        cout << "No PGM images found!" << endl;
        return 1;
    }

    // 2. Load images before benchmarking
    vector<Image> images(paths.size());

    for (size_t i = 0; i < paths.size(); i++) {
        if (!load_pgm(paths[i], images[i])) {
            cout << "Failed to load: " << paths[i] << endl;
            return 1;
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
    csv << "Schedule,Threads,Time_ms,Speedup,Efficiency\n";

    

    // 3. Test each scheduling method
for (int s = 0; s < 3; s++) {

    double baseline = 0;

    for (int t = 0; t < 5; t++) {

            int threads = thread_counts[t];

            omp_set_num_threads(threads);
            omp_set_schedule(schedules[s], 1);

            double total_time = 0;

            // Run three times and calculate average
            for (int repeat = 0; repeat < 3; repeat++) {

                double start = omp_get_wtime();

                #pragma omp parallel for schedule(runtime)
                for (int i = 0; i < (int)images.size(); i++) {
                    process_image(images[i]);
                }

                total_time += (omp_get_wtime() - start) * 1000;
            }            double avg_time = total_time / 3.0;

            if (threads == 1) {
    baseline = avg_time;
}

            double speedup = baseline / avg_time;
            double efficiency = speedup / threads;

            cout << names[s]
                 << " | Threads: " << threads
                 << " | Time: " << avg_time << " ms"
                 << " | Speedup: " << speedup
                 << " | Efficiency: " << efficiency << endl;

            csv << names[s] << ","
                << threads << ","
                << avg_time << ","
                << speedup << ","
                << efficiency << "\n";
        }
    }
// 4. Verify all images
int passed = 0;

for (size_t i = 0; i < images.size(); i++) {
    if (verify_image(images[i])) {
        passed++;
    }
}

cout << "\n--- Accuracy Verification ---\n";
cout << "Total Images : " << images.size() << endl;
cout << "Passed       : " << passed << endl;
cout << "Failed       : " << images.size() - passed << endl;
cout << "Status       : "
     << (passed == (int)images.size() ? "PASSED" : "FAILED")
     << endl;
    csv.close();

    cout << "\nBenchmark completed!" << endl;
    cout << "Results saved to data/batch_results.csv" << endl;

    return 0;
}

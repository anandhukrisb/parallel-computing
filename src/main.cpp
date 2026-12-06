#include "image.h"
#include "pipeline.h"
#include "timer.h"

#include <iostream>
#include <omp.h>
#include <string>

static void print_usage() {
    std::cout << "Usage: ./medpipe [options]\n"
              << "  --phantom          Generate and test on a 512x512 synthetic MRI\n"
              << "  --input <path>     Load a binary PGM (P5) image\n"
              << "  --output <path>    Save output mask PGM (default: data/out_mask.pgm)\n"
              << "  --threads <N>      Number of OpenMP threads (default: 4)\n"
              << "  --verify           Run both 1-core and OpenMP, and verify accuracy\n";
}

int main(int argc, char* argv[]) {
    bool use_phantom = true;
    bool run_verify = false;
    int threads = 4;
    std::string input_path;
    std::string output_path = "data/out_mask.pgm";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--phantom") {
            use_phantom = true;
        } else if (arg == "--input" && i + 1 < argc) {
            use_phantom = false;
            input_path = argv[++i];
        } else if (arg == "--output" && i + 1 < argc) {
            output_path = argv[++i];
        } else if (arg == "--threads" && i + 1 < argc) {
            threads = std::stoi(argv[++i]);
        } else if (arg == "--verify") {
            run_verify = true;
        } else if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
    }

    omp_set_num_threads(threads);

    std::cout << "=== Parallel Medical Image Processing Pipeline ===\n";
    std::cout << "OpenMP Threads: " << omp_get_max_threads() << "\n";

    PipelineTimings t_omp{};
    Stopwatch sw;

    // 1. Load or generate image
    Image input;
    sw.start();
    if (use_phantom) {
        input = generate_phantom_mri(512, 512, 42);
        save_pgm("data/phantom_input.pgm", input);
        std::cout << "Generated synthetic phantom MRI: data/phantom_input.pgm (512x512)\n";
    } else {
        if (!load_pgm(input_path, input)) {
            return 1;
        }
        std::cout << "Loaded image: " << input_path
                  << " (" << input.width << "x" << input.height << ")\n";
    }
    t_omp.io_read_ms = sw.elapsed_ms();

    // 2. Run OpenMP pipeline (Double-buffered: separate buf_a and buf_b)
    Image denoised, contrasted, edges, mask_omp;

    std::cout << "[1/4] Denoising (Gaussian 3x3)..." << std::flush;
    sw.start();
    omp_gaussian_3x3(input, denoised);
    t_omp.denoise_ms = sw.elapsed_ms();
    std::cout << " done (" << t_omp.denoise_ms << " ms)\n";

    std::cout << "[2/4] Enhancing contrast (Histogram Equalization)..." << std::flush;
    sw.start();
    omp_hist_eq(denoised, contrasted);
    t_omp.contrast_ms = sw.elapsed_ms();
    std::cout << " done (" << t_omp.contrast_ms << " ms)\n";

    std::cout << "[3/4] Detecting edges (Sobel)..." << std::flush;
    sw.start();
    omp_sobel(contrasted, edges);
    t_omp.edge_ms = sw.elapsed_ms();
    std::cout << " done (" << t_omp.edge_ms << " ms)\n";

    std::cout << "[4/4] Segmenting tumor (Otsu + K-Means)..." << std::flush;
    sw.start();
    double tumor_pct_omp = omp_tumor_segment(contrasted, mask_omp);
    t_omp.segment_ms = sw.elapsed_ms();
    std::cout << " done (" << t_omp.segment_ms << " ms)\n";

    // 3. Save output mask
    sw.start();
    save_pgm(output_path, mask_omp);
    t_omp.io_write_ms = sw.elapsed_ms();

    std::cout << "\n--- OpenMP Timings (" << threads << " threads) ---\n"
              << "  Disk I/O Read : " << t_omp.io_read_ms << " ms\n"
              << "  Denoise       : " << t_omp.denoise_ms << " ms\n"
              << "  Contrast      : " << t_omp.contrast_ms << " ms\n"
              << "  Edge          : " << t_omp.edge_ms << " ms\n"
              << "  Segmentation  : " << t_omp.segment_ms << " ms\n"
              << "  Compute Total : " << t_omp.compute_total_ms() << " ms\n"
              << "  Disk I/O Write: " << t_omp.io_write_ms << " ms\n"
              << "  Tumor Area    : " << tumor_pct_omp << " %\n"
              << "  Saved Mask    : " << output_path << "\n";

    // 4. Optional Accuracy Verification against 1-core Sequential Baseline
    if (run_verify) {
        std::cout << "\n[Verify] Running 1-core sequential baseline..." << std::flush;
        Image seq_d, seq_c, seq_m;
        sw.start();
        seq_gaussian_3x3(input, seq_d);
        seq_hist_eq(seq_d, seq_c);
        double tumor_pct_seq = seq_tumor_segment(seq_c, seq_m);
        double seq_ms = sw.elapsed_ms();
        std::cout << " done (" << seq_ms << " ms)\n";

        AccuracyReport acc = verify_accuracy(seq_m, mask_omp, 1);
        std::cout << "\n--- Accuracy Verification (1-core vs " << threads << "-thread OpenMP) ---\n"
                  << "  Sequential Compute : " << seq_ms << " ms\n"
                  << "  Max Pixel Diff     : " << acc.max_pixel_diff << "\n"
                  << "  PSNR               : " << acc.psnr_db << " dB\n"
                  << "  Seq Tumor %        : " << tumor_pct_seq << " %\n"
                  << "  OMP Tumor %        : " << tumor_pct_omp << " %\n"
                  << "  Status             : " << (acc.passed ? "PASSED" : "FAILED") << "\n";
    }

    return 0;
}

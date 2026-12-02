#include "image.h"
#include "pipeline.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

namespace {

// Skip PGM comments (# ...) and whitespace
void skip_pgm_comments(std::istream& in) {
    char ch;
    while (in >> std::ws && in.peek() == '#') {
        std::string line;
        std::getline(in, line);
    }
    (void)ch;
}

} // namespace

bool load_pgm(const std::string& path, Image& out_img) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Cannot open PGM file for reading: " << path << "\n";
        return false;
    }

    std::string magic;
    file >> magic;
    if (magic != "P5") {
        std::cerr << "Error: Only binary PGM (P5) is supported, got: " << magic << "\n";
        return false;
    }

    skip_pgm_comments(file);
    int w = 0, h = 0, maxval = 0;
    file >> w;
    skip_pgm_comments(file);
    file >> h;
    skip_pgm_comments(file);
    file >> maxval;
    file.get(); // consume single whitespace byte after maxval

    if (w <= 0 || h <= 0 || maxval != 255) {
        std::cerr << "Error: Invalid PGM header in " << path << "\n";
        return false;
    }

    out_img.allocate(w, h);
    file.read(reinterpret_cast<char*>(out_img.data), std::streamsize(w) * h);
    if (!file) {
        std::cerr << "Error: Failed to read pixel data from " << path << "\n";
        return false;
    }
    return true;
}

bool save_pgm(const std::string& path, const Image& img) {
    if (img.empty()) {
        std::cerr << "Error: Cannot save empty image to " << path << "\n";
        return false;
    }

    std::ofstream file(path, std::ios::binary);
    if (!file) {
        std::cerr << "Error: Cannot open PGM file for writing: " << path << "\n";
        return false;
    }

    file << "P5\n" << img.width << " " << img.height << "\n255\n";
    file.write(reinterpret_cast<const char*>(img.data), std::streamsize(img.width) * img.height);
    return static_cast<bool>(file);
}

Image generate_phantom_mri(int width, int height, unsigned int seed) {
    Image img(width, height);

    const double cx = width * 0.5;
    const double cy = height * 0.5;
    const double skull_r = std::min(width, height) * 0.40;
    const double brain_r = std::min(width, height) * 0.35;

    // Off-center synthetic tumor
    const double tx = cx + width * 0.12;
    const double ty = cy - height * 0.08;
    const double tumor_r = std::min(width, height) * 0.075;

    std::mt19937 rng(seed);
    std::normal_distribution<double> gauss_noise(0.0, 12.0);
    std::uniform_real_distribution<double> salt_pepper(0.0, 1.0);

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            double dist_center = std::hypot(x - cx, y - cy);
            double dist_tumor = std::hypot(x - tx, y - ty);

            double val = 10.0; // Dark air background
            if (dist_center <= skull_r && dist_center > brain_r) {
                val = 190.0; // Bright skull ring
            } else if (dist_center <= brain_r) {
                val = 95.0;  // Healthy gray brain tissue
                if (dist_tumor <= tumor_r) {
                    val = 230.0; // Bright hyperintense tumor
                }
            }

            // Add realistic scanner grain + occasional salt-and-pepper static
            val += gauss_noise(rng);
            double sp = salt_pepper(rng);
            if (sp < 0.005) val = 0.0;
            else if (sp > 0.995) val = 255.0;

            img.at(y, x) = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
        }
    }
    return img;
}

AccuracyReport verify_accuracy(const Image& seq_out, const Image& omp_out, int allowed_diff) {
    AccuracyReport rep{};
    if (seq_out.width != omp_out.width || seq_out.height != omp_out.height || seq_out.empty()) {
        rep.passed = false;
        return rep;
    }

    const size_t n = seq_out.num_pixels();
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    int max_diff = 0;

    for (size_t i = 0; i < n; ++i) {
        int d = std::abs(int(seq_out.data[i]) - int(omp_out.data[i]));
        if (d > max_diff) max_diff = d;
        sum_abs += d;
        sum_sq += double(d) * d;
    }

    rep.max_pixel_diff = max_diff;
    rep.mean_abs_error = sum_abs / double(n);
    if (sum_sq == 0.0) {
        rep.psnr_db = 999.0; // Identical
    } else {
        double mse = sum_sq / double(n);
        rep.psnr_db = 10.0 * std::log10((255.0 * 255.0) / mse);
    }
    rep.passed = (max_diff <= allowed_diff);
    return rep;
}

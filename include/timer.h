#pragma once

#include <chrono>

// Simple high-resolution stopwatch in milliseconds
class Stopwatch {
public:
    void start() {
        start_time_ = std::chrono::steady_clock::now();
    }

    double elapsed_ms() const {
        auto end_time = std::chrono::steady_clock::now();
        std::chrono::duration<double, std::milli> diff = end_time - start_time_;
        return diff.count();
    }

private:
    std::chrono::steady_clock::time_point start_time_{};
};

// Separates Disk I/O time from CPU Compute time (important for Amdahl's Law)
struct PipelineTimings {
    double io_read_ms = 0.0;
    double denoise_ms = 0.0;
    double contrast_ms = 0.0;
    double edge_ms = 0.0;
    double segment_ms = 0.0;
    double io_write_ms = 0.0;

    double compute_total_ms() const {
        return denoise_ms + contrast_ms + edge_ms + segment_ms;
    }

    double end_to_end_ms() const {
        return io_read_ms + compute_total_ms() + io_write_ms;
    }
};

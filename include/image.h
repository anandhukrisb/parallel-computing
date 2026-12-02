#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <algorithm>

// Shared 1D row-major grayscale image (0 = black, 255 = white).
// Memory is 64-byte aligned to support SIMD and prevent cache false sharing.
struct Image {
    int width = 0;
    int height = 0;
    uint8_t* data = nullptr;

    Image() = default;

    Image(int w, int h) { allocate(w, h); }

    ~Image() { release(); }

    // Copy constructor & assignment (deep copy)
    Image(const Image& other) {
        if (other.data && other.width > 0 && other.height > 0) {
            allocate(other.width, other.height);
            std::memcpy(data, other.data, size_t(width) * height);
        }
    }

    Image& operator=(const Image& other) {
        if (this == &other) return *this;
        release();
        if (other.data && other.width > 0 && other.height > 0) {
            allocate(other.width, other.height);
            std::memcpy(data, other.data, size_t(width) * height);
        }
        return *this;
    }

    // Move constructor & assignment
    Image(Image&& other) noexcept
        : width(other.width), height(other.height), data(other.data) {
        other.width = 0;
        other.height = 0;
        other.data = nullptr;
    }

    Image& operator=(Image&& other) noexcept {
        if (this == &other) return *this;
        release();
        width = other.width;
        height = other.height;
        data = other.data;
        other.width = 0;
        other.height = 0;
        other.data = nullptr;
        return *this;
    }

    void allocate(int w, int h) {
        release();
        width = w;
        height = h;
        size_t raw_bytes = size_t(w) * size_t(h);
        // std::aligned_alloc requires size to be a multiple of alignment (64)
        size_t padded_bytes = ((raw_bytes + 63) / 64) * 64;
        data = static_cast<uint8_t*>(std::aligned_alloc(64, padded_bytes));
        if (data) {
            std::memset(data, 0, padded_bytes);
        }
    }

    void release() {
        if (data) {
            std::free(data);
            data = nullptr;
        }
        width = 0;
        height = 0;
    }

    bool empty() const { return data == nullptr || width <= 0 || height <= 0; }

    size_t num_pixels() const { return size_t(width) * size_t(height); }

    // Safe 1D access: row y, column x
    inline uint8_t& at(int y, int x) { return data[size_t(y) * width + x]; }
    inline uint8_t at(int y, int x) const { return data[size_t(y) * width + x]; }

    // Clamped access (useful for edge/border pixels)
    inline uint8_t at_clamped(int y, int x) const {
        int cy = std::clamp(y, 0, height - 1);
        int cx = std::clamp(x, 0, width - 1);
        return data[size_t(cy) * width + cx];
    }
};

// Load and save binary grayscale PGM (P5) images
bool load_pgm(const std::string& path, Image& out_img);
bool save_pgm(const std::string& path, const Image& img);

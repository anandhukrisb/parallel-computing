# Parallel Medical Image Processing & Tumor Segmentation

A C++17 + OpenMP pipeline that loads grayscale MRI/CT slices, removes scanner noise, enhances contrast, detects edges, and automatically segments tumors to compute **Tumor Area %** across multiple CPU threads.

---

## Prerequisites

- **Linux or Windows WSL (Ubuntu)** with `g++` (OpenMP support) and `make`
  ```bash
  sudo apt update && sudo apt install -y g++ make
  ```

---

## Quick Start (Build & Run)

1. **Clone the repository:**
   ```bash
   git clone https://github.com/anandhukrisb/parallel-computing.git
   cd parallel-computing
   ```

2. **Compile and run the starter test** (generates a `512x512` synthetic brain MRI, runs 8 OpenMP threads, and verifies accuracy against the 1-core baseline):
   ```bash
   make run
   ```
   *(On Windows PowerShell, run: `wsl bash -c "cd /mnt/c/Users/anand/Desktop/parallel && make run"` — adjust the path to match your folder.)*

---

## CLI Options

Compile first with `make`, then run `./medpipe`:

| Flag | Description | Example |
| :--- | :--- | :--- |
| `--phantom` | Generate & test on a `512x512` synthetic brain MRI (default) | `./medpipe --phantom` |
| `--input <path>` | Load a binary grayscale PGM (`P5`) image | `./medpipe --input data/slice_001.pgm` |
| `--output <path>` | Path to save the output tumor mask (default: `data/out_mask.pgm`) | `./medpipe --output data/mask_001.pgm` |
| `--threads <N>` | Number of OpenMP threads to use (default: `4`) | `./medpipe --threads 8` |
| `--verify` | Compare OpenMP output against 1-core sequential baseline | `./medpipe --phantom --threads 8 --verify` |
| `--help` | Show usage help | `./medpipe --help` |

To clean compiled binaries and generated `.pgm` files:
```bash
make clean
```

---

## Project Structure & Team Guide

```text
├── include/
│   ├── image.h          # Shared 64-byte aligned 1D Image struct + PGM loader/saver
│   ├── pipeline.h       # Function contracts for every team module
│   └── timer.h          # Stopwatch separating Disk I/O time from CPU Compute time
├── src/
│   ├── main.cpp         # CLI runner, pipeline orchestration & verification
│   ├── image_io.cpp     # PGM I/O, synthetic phantom generator & PSNR/diff checker
│   └── stages_stub.cpp  # <-- Teammates: replace your TODO functions here
├── data/                # Put converted .pgm MRI slices here (ignored by git)
├── scripts/             # Helper scripts for dataset prep & scaling plots
└── Makefile
```

### Where Each Teammate Codes
Open `src/stages_stub.cpp` and implement your `seq_*` (1-core baseline) and `omp_*` (parallel OpenMP) functions declared in `include/pipeline.h`. Always read from `in` (`in.at(y, x)` or `in.at_clamped(y, x)`) and write to `out` so threads never overwrite shared input data.

- **Anandhu Krishna B:** Core framework, `Image` 1D layout, PGM I/O, phantom generator, accuracy verifier & integration
- **M S Vismaya:** `seq_gaussian_3x3`, `omp_gaussian_3x3`, `seq_median_3x3`, `omp_median_3x3`
- **Sam Joseph:** `seq_hist_eq`, `omp_hist_eq`, `seq_sobel`, `omp_sobel`
- **Hafiz:** `seq_tumor_segment`, `omp_tumor_segment` (Otsu + K-Means + Tumor Area %)
- **Daya Mathew:** 100+ `.pgm` MRI slice preparation, batch scheduling (`static` / `dynamic` / `guided`), multi-PC runner & Speedup/Efficiency graphs

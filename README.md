# CUDA Image Thresholding with Shared Memory

This project implements a high-performance image thresholding algorithm using **CUDA C++** and **Shared Memory** optimization.

## Features
- **2D Grid/Block Mapping:** Optimized for image processing.
- **Shared Memory Tiling:** Efficient data access within thread blocks.
- **Warp-aligned:** Uses 32x32 block sizes for maximum throughput on NVIDIA GPUs.

## Prerequisites
- Ubuntu 22.04+ (Recommended)
- NVIDIA Driver & CUDA Toolkit
- GCC/G++ compiler

## How to Compile & Run
```bash
nvcc -arch=sm_86 threshold.cu -o threshold
./threshold
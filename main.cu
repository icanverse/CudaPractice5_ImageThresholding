#include <iostream>
#include <cuda_runtime.h>
#include <ctime>

#define TILE_SIZE 32

__global__ void thresholding(const float* source, float* result, int width, int height) {
    __shared__ float tile[TILE_SIZE][TILE_SIZE];

    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;

    unsigned int index = y * width + x;

    if (x < width && y < height) {
        tile[threadIdx.y][threadIdx.x] = source[index];
    } else {
        tile[threadIdx.y][threadIdx.x] = 0;
    }

    __syncthreads();

    if (x < width && y < height) {
        if (tile[threadIdx.y][threadIdx.x] > 128) {
            result[index] = 255;
        } else {
            result[index] = 0;
        }
    }
}

int main() {
    const int width = 512;
    const int height = 512;
    size_t size = width * height * sizeof(float);

    float *h_source = (float*)malloc(size);
    float *h_result = (float*)malloc(size);

    srand(time(NULL));
    for (int i = 0; i < width * height; i++) {
        h_source[i] = static_cast<float>(rand() % 256);
    }

    float *d_source, *d_result;
    cudaMalloc(&d_source, size);
    cudaMalloc(&d_result, size);

    cudaMemcpy(d_source, h_source, size, cudaMemcpyHostToDevice);

    dim3 threadsPerBlock(TILE_SIZE, TILE_SIZE);
    dim3 blocksPerGrid((width + TILE_SIZE - 1) / TILE_SIZE,
                       (height + TILE_SIZE - 1) / TILE_SIZE);

    thresholding<<<blocksPerGrid, threadsPerBlock>>>(d_source, d_result, width, height);

    cudaMemcpy(h_result, d_result, size, cudaMemcpyDeviceToHost);

    std::cout << "Ilk 5 sonuc: ";
    for(int i=0; i<5; i++) std::cout << h_result[i] << " ";
    std::cout << std::endl;

    // 7. Temizlik
    cudaFree(d_source);
    cudaFree(d_result);
    free(h_source);
    free(h_result);

    return 0;
}
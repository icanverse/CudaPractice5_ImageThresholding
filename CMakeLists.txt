cmake_minimum_required(VERSION 4.1)
project(CudaPractice5_ImageThresholding CUDA)

set(CMAKE_CUDA_STANDARD 20)

add_executable(CudaPractice5_ImageThresholding main.cu)

set_target_properties(CudaPractice5_ImageThresholding PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)

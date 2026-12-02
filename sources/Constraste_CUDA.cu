#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define PIXEL_TYPE unsigned char
#include "pgm_typed.h"

namespace {

constexpr int block_size = 256;

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t error = (call);                                          \
        if (error != cudaSuccess) {                                          \
            fprintf(stderr, "Erreur CUDA (%s:%d): %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(error));                              \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

__global__ void reduce_min_max(const unsigned char *pixels, size_t count,
                               int *min_max)
{
    __shared__ int block_min[block_size];
    __shared__ int block_max[block_size];

    unsigned int thread = threadIdx.x;
    size_t index = (size_t)blockIdx.x * blockDim.x + thread;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    int local_min = 255;
    int local_max = 0;

    for (; index < count; index += stride) {
        int pixel = pixels[index];
        if (pixel < local_min)
            local_min = pixel;
        if (pixel > local_max)
            local_max = pixel;
    }

    block_min[thread] = local_min;
    block_max[thread] = local_max;
    __syncthreads();

    for (unsigned int offset = block_size / 2; offset > 0; offset >>= 1) {
        if (thread < offset) {
            if (block_min[thread + offset] < block_min[thread])
                block_min[thread] = block_min[thread + offset];
            if (block_max[thread + offset] > block_max[thread])
                block_max[thread] = block_max[thread + offset];
        }
        __syncthreads();
    }

    if (thread == 0) {
        atomicMin(&min_max[0], block_min[0]);
        atomicMax(&min_max[1], block_max[0]);
    }
}

__global__ void stretch_contrast(const unsigned char *input,
                                 unsigned char *output, size_t count,
                                 const int *min_max)
{
    size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)blockDim.x * gridDim.x;
    int min_value = min_max[0];
    int max_value = min_max[1];

    if (max_value == min_value) {
        for (; index < count; index += stride)
            output[index] = 0;
        return;
    }

    float scale = 255.0f / (float)(max_value - min_value);
    for (; index < count; index += stride) {
        int value = (int)(((int)input[index] - min_value) * scale);
        output[index] = (unsigned char)value;
    }
}

unsigned int grid_size_for(size_t count)
{
    size_t blocks = count / block_size + (count % block_size != 0);
    if (blocks > 65535)
        blocks = 65535;
    return (unsigned int)blocks;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "Usage : %s image.pgm\n", argv[0]);
        return EXIT_FAILURE;
    }

    TypedImage input = read_pgm_typed(argv[1]);
    size_t count = (size_t)input.width * (size_t)input.height;
    if (count > SIZE_MAX / sizeof(*input.data)) {
        fprintf(stderr, "Erreur : image trop volumineuse\n");
        free(input.data);
        return EXIT_FAILURE;
    }

    TypedImage output = {
        input.width,
        input.height,
        input.maxval,
        (unsigned char *)malloc(count * sizeof(*output.data))
    };
    typed_check_alloc(output.data);

    const char *image_name = strrchr(argv[1], '/');
    image_name = image_name == nullptr ? argv[1] : image_name + 1;
    std::string destination =
        std::string("results/images/") + image_name + "_CUDA_new.pgm";

    unsigned char *device_input = nullptr;
    unsigned char *device_output = nullptr;
    int *device_min_max = nullptr;
    cudaEvent_t kernel_start;
    cudaEvent_t kernel_stop;
    CUDA_CHECK(cudaEventCreate(&kernel_start));
    CUDA_CHECK(cudaEventCreate(&kernel_stop));

    const size_t image_bytes = count * sizeof(*input.data);
    auto global_start = std::chrono::steady_clock::now();

    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_input), image_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_output), image_bytes));
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&device_min_max),
                          2 * sizeof(*device_min_max)));

    int initial_min_max[2] = {255, 0};
    CUDA_CHECK(cudaMemcpy(device_input, input.data, image_bytes,
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_min_max, initial_min_max,
                          sizeof(initial_min_max), cudaMemcpyHostToDevice));

    unsigned int grid_size = grid_size_for(count);
    CUDA_CHECK(cudaEventRecord(kernel_start));
    reduce_min_max<<<grid_size, block_size>>>(device_input, count,
                                               device_min_max);
    CUDA_CHECK(cudaGetLastError());
    stretch_contrast<<<grid_size, block_size>>>(device_input, device_output,
                                                count, device_min_max);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(kernel_stop));
    CUDA_CHECK(cudaEventSynchronize(kernel_stop));

    float kernel_milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_milliseconds, kernel_start,
                                    kernel_stop));
    CUDA_CHECK(cudaMemcpy(output.data, device_output, image_bytes,
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(device_input));
    CUDA_CHECK(cudaFree(device_output));
    CUDA_CHECK(cudaFree(device_min_max));
    auto global_stop = std::chrono::steady_clock::now();
    double global_seconds =
        std::chrono::duration<double>(global_stop - global_start).count();

    CUDA_CHECK(cudaEventDestroy(kernel_start));
    CUDA_CHECK(cudaEventDestroy(kernel_stop));

    printf("Image traitée sur CUDA (%dx%d)\n", input.width, input.height);
    printf("Temps CUDA coeur : %.9f s\n", kernel_milliseconds / 1000.0);
    printf("Temps CUDA global (mémoire + calcul) : %.9f s\n", global_seconds);

    write_pgm_typed(destination.c_str(), output);
    printf("Résultat écrit dans : %s\n", destination.c_str());

    free(input.data);
    free(output.data);
    return EXIT_SUCCESS;
}

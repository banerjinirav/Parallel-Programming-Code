#include <stdio.h>
#include <cuda_runtime.h>
#include "matmul_cuda.h"

static float *dA = NULL;
static float *dB = NULL;
static float *dC = NULL;
static int matrixN = 0;
static int localRows = 0;

__global__ void basic_matmul(const float *A, const float *B, float *C,
                             int n, int rows, int first)
{
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows && col < n) {
        float sum = 0;
        for (int k = 0; k < rows; k++)
            sum += A[(size_t)row * n + first + k] * B[(size_t)k * n + col];
        C[(size_t)row * n + col] += sum;
    }
}

__global__ void tiled_matmul(const float *A, const float *B, float *C,
                             int n, int rows, int first)
{
    __shared__ float ta[16][16];
    __shared__ float tb[16][16];

    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float sum = 0;

    for (int start = 0; start < rows; start += 16) {
        int k1 = start + threadIdx.x;
        int k2 = start + threadIdx.y;

        if (row < rows && k1 < rows)
            ta[threadIdx.y][threadIdx.x] = A[(size_t)row * n + first + k1];
        else
            ta[threadIdx.y][threadIdx.x] = 0;

        if (k2 < rows && col < n)
            tb[threadIdx.y][threadIdx.x] = B[(size_t)k2 * n + col];
        else
            tb[threadIdx.y][threadIdx.x] = 0;

        __syncthreads();

        for (int k = 0; k < 16; k++)
            sum += ta[threadIdx.y][k] * tb[k][threadIdx.x];

        __syncthreads();
    }

    if (row < rows && col < n)
        C[(size_t)row * n + col] += sum;
}

static int cuda_check(cudaError_t err)
{
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

extern "C" int gpu_count(void)
{
    int count = 0;
    if (cuda_check(cudaGetDeviceCount(&count)))
        return -1;
    return count;
}

extern "C" int gpu_init(int device, int n, int rows, const float *A)
{
    matrixN = n;
    localRows = rows;
    size_t bytes = (size_t)rows * n * sizeof(float);

    if (cuda_check(cudaSetDevice(device))) return 1;
    if (cuda_check(cudaMalloc((void **)&dA, bytes))) return 1;
    if (cuda_check(cudaMalloc((void **)&dB, bytes))) return 1;
    if (cuda_check(cudaMalloc((void **)&dC, bytes))) return 1;
    if (cuda_check(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice))) return 1;
    if (cuda_check(cudaMemset(dC, 0, bytes))) return 1;
    return 0;
}

extern "C" int gpu_load_b(const float *B)
{
    size_t bytes = (size_t)localRows * matrixN * sizeof(float);
    return cuda_check(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));
}

extern "C" int gpu_run(int owner, int tiled)
{
    dim3 threads(16, 16);
    dim3 blocks((matrixN + 15) / 16, (localRows + 15) / 16);
    int first = owner * localRows;

    if (tiled)
        tiled_matmul<<<blocks, threads>>>(dA, dB, dC, matrixN, localRows, first);
    else
        basic_matmul<<<blocks, threads>>>(dA, dB, dC, matrixN, localRows, first);

    if (cuda_check(cudaGetLastError())) return 1;
    return cuda_check(cudaDeviceSynchronize());
}

extern "C" int gpu_finish(float *C)
{
    size_t bytes = (size_t)localRows * matrixN * sizeof(float);
    int bad = cuda_check(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    dA = NULL;
    dB = NULL;
    dC = NULL;
    return bad;
}

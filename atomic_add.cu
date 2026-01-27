#include <cuda_runtime.h>
#include <vector>
#include <iostream>
__global__ void reduce_naive(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(out, x[i]);
    }
}


__inline__ __device__ float warpReduceSum(float val) {
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__global__ void reduce_warp(const float* x, float* out, int n) {
    float sum = 0.0f;
    int i = blockIdx.x * blockDim.x * 2 + threadIdx.x;

    if (i < n) sum += x[i];
    if (i + blockDim.x < n) sum += x[i + blockDim.x];

    sum = warpReduceSum(sum);

    __shared__ float warp_sums[32];  // max 32 warps
    int lane = threadIdx.x % warpSize;
    int warp_id = threadIdx.x / warpSize;

    if (lane == 0) warp_sums[warp_id] = sum;
    __syncthreads();

    if (warp_id == 0) {
        sum = (lane < blockDim.x / warpSize) ? warp_sums[lane] : 0.0f;
        sum = warpReduceSum(sum);
        if (lane == 0) out[blockIdx.x] = sum;
    }
}

int main() {
    int N = 1 << 24;  // ~16M
    std::vector<float> h_x(N, 1.0f);

    float *d_x, *d_out;
    cudaMalloc(&d_x, N * sizeof(float));
    cudaMalloc(&d_out, 1024 * sizeof(float));

    cudaMemcpy(d_x, h_x.data(), N * sizeof(float), cudaMemcpyHostToDevice);

    dim3 block(256);
    dim3 grid((N + block.x - 1) / block.x);

    reduce_shared<<<grid, block, block.x * sizeof(float)>>>(d_x, d_out, N);

    cudaDeviceSynchronize();
    std::cout << "Done\n";
}

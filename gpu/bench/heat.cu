// SPDX-License-Identifier: MIT
// CUDA C++ twin of heat_step in ../grid/kernels.blood. Same order of arithmetic,
// index widths and launch shape. It is a measuring instrument only.
#include <chrono>
#include <charconv>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

#ifndef CENTER_WEIGHT
#define CENTER_WEIGHT 6.0 // The failing control builds with another value.
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e_)); exit(1); } } while (0)

extern "C" __global__ void heat_step(const double* src, double* dst,
                                     uint32_t nx, uint32_t ny, uint32_t nz, double rate) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    uint32_t z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x == 0 || x >= nx - 1 || y == 0 || y >= ny - 1 || z == 0 || z >= nz - 1) return;

    uint64_t row = nx;
    uint64_t plane = row * ny;
    uint64_t i = ((uint64_t)z * ny + y) * row + x;
    double across = src[i - 1] + src[i + 1];
    double down = src[i - row] + src[i + row];
    double deep = src[i - plane] + src[i + plane];
    double center = src[i];
    dst[i] = center + rate * (across + down + deep - CENTER_WEIGHT * center);
}

static uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

// heat FIELD N STEPS BATCHES OUT|-
// FIELD starts with N^3 little-endian doubles. Prints "batch steps nanoseconds".
int main(int argc, char** argv) {
    if (argc != 6) { fprintf(stderr, "usage: heat FIELD N STEPS BATCHES OUT|-\n"); return 2; }
    uint32_t n;
    uint64_t steps, batches;
    auto positive = [](const char* s, auto& v) {
        const char* end = s + strlen(s);
        auto result = std::from_chars(s, end, v);
        return result.ec == std::errc{} && result.ptr == end && v > 0;
    };
    if (!positive(argv[2], n) || n < 3 || n > 512 ||
        !positive(argv[3], steps) || !positive(argv[4], batches)) {
        fprintf(stderr, "expected N in 3..512 and positive steps and batches\n");
        return 2;
    }
    uint64_t count = (uint64_t)n * n * n;
    std::vector<double> host(count);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(host.data(), 8, count, f) != count) { fprintf(stderr, "cannot read field\n"); return 1; }
    fclose(f);
    double *src, *dst;
    CK(cudaMalloc(&src, count * 8));
    CK(cudaMalloc(&dst, count * 8));
    CK(cudaMemcpy(src, host.data(), count * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dst, host.data(), count * 8, cudaMemcpyHostToDevice));
    dim3 block(16, 4, 2), grid((n - 1) / 16 + 1, (n - 1) / 4 + 1, (n - 1) / 2 + 1);
    for (uint64_t b = 0; b < batches; b++) {
        CK(cudaDeviceSynchronize());
        uint64_t start = now_ns();
        for (uint64_t s = 0; s < steps; s++) {
            heat_step<<<grid, block>>>(src, dst, n, n, n, 0.1);
            CK(cudaGetLastError());
            std::swap(src, dst);
        }
        CK(cudaDeviceSynchronize());
        uint64_t stop = now_ns();
        printf("%llu %llu %llu\n", (unsigned long long)b, (unsigned long long)steps,
               (unsigned long long)(stop - start));
    }
    if (strcmp(argv[5], "-") != 0) {
        CK(cudaMemcpy(host.data(), src, count * 8, cudaMemcpyDeviceToHost));
        FILE* o = fopen(argv[5], "wb");
        if (!o || fwrite(host.data(), 8, count, o) != count || fclose(o)) { fprintf(stderr, "cannot write output\n"); return 1; }
    }
    CK(cudaFree(src));
    CK(cudaFree(dst));
    return fflush(stdout) || ferror(stdout) ? 1 : 0;
}

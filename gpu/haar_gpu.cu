// Wavelet GPU Kernel -- single-level 2D Haar transform benchmark.
//
// Build (from a VS developer prompt or after vcvars64.bat):
//   nvcc -O3 -arch=sm_89 gpu/haar_gpu.cu -o gpu/haar_gpu.exe
// Run:
//   gpu/haar_gpu.exe
//
// Reports per size N: kernel time for the row+column passes and effective
// bandwidth. A host reference checks the result.

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

constexpr float S = 0.70710678f;

__global__ void haar_rows(const float *in, float *out, int N) {
  int pairs = N >> 1;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * pairs) return;
  int r = idx / pairs;
  int p = idx - r * pairs;
  int i0 = r * N + 2 * p;
  float a = (in[i0] + in[i0 + 1]) * S;
  float d = (in[i0] - in[i0 + 1]) * S;
  out[r * N + p] = a;
  out[r * N + pairs + p] = d;
}

__global__ void haar_cols(const float *in, float *out, int N) {
  int pairs = N >> 1;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * pairs) return;
  int c = idx / pairs;
  int p = idx - c * pairs;
  int i0 = (2 * p) * N + c;
  float a = (in[i0] + in[i0 + N]) * S;
  float d = (in[i0] - in[i0 + N]) * S;
  out[p * N + c] = a;
  out[(pairs + p) * N + c] = d;
}

// Host reference: one full level (rows then columns).
static void hostHaar(const float *in, float *out, int N) {
  float *tmp = (float *)malloc((size_t)N * N * sizeof(float));
  for (int r = 0; r < N; r++) {
    for (int p = 0; p < N / 2; p++) {
      float x0 = in[r * N + 2 * p];
      float x1 = in[r * N + 2 * p + 1];
      tmp[r * N + p] = (x0 + x1) * S;
      tmp[r * N + N / 2 + p] = (x0 - x1) * S;
    }
  }
  for (int c = 0; c < N; c++) {
    for (int p = 0; p < N / 2; p++) {
      float x0 = tmp[(2 * p) * N + c];
      float x1 = tmp[(2 * p + 1) * N + c];
      out[p * N + c] = (x0 + x1) * S;
      out[(N / 2 + p) * N + c] = (x0 - x1) * S;
    }
  }
  free(tmp);
}

int main() {
  const int sizes[] = {512, 1024, 2048, 4096};
  const int reps = 100;
  const int threads = 256;

  printf("device: ");
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("%s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  for (int si = 0; si < 4; si++) {
    int N = sizes[si];
    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(float);
    float *h = (float *)malloc(bytes);
    for (size_t i = 0; i < count; i++) h[i] = (float)((i * 2654435761u) % 1000) / 1000.0f;

    float *dA, *dB;
    CK(cudaMalloc(&dA, bytes));
    CK(cudaMalloc(&dB, bytes));
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));

    int blocks = (int)((count / 2 + threads - 1) / threads);
    for (int i = 0; i < 10; i++) {
      haar_rows<<<blocks, threads>>>(dA, dB, N);
      haar_cols<<<blocks, threads>>>(dB, dA, N);
    }
    CK(cudaDeviceSynchronize());

    // correctness: reset, run one level, compare with the host reference
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    haar_rows<<<blocks, threads>>>(dA, dB, N);
    haar_cols<<<blocks, threads>>>(dB, dA, N);
    CK(cudaDeviceSynchronize());
    float *ref = (float *)malloc(bytes);
    float *got = (float *)malloc(bytes);
    hostHaar(h, ref, N);
    CK(cudaMemcpy(got, dA, bytes, cudaMemcpyDeviceToHost));
    double maxErr = 0;
    for (size_t i = 0; i < count; i++) maxErr = fmax(maxErr, fabs((double)ref[i] - got[i]));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; i++) {
      haar_rows<<<blocks, threads>>>(dA, dB, N);
      haar_cols<<<blocks, threads>>>(dB, dA, N);
    }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    double per = ms / reps;
    double gb = (4.0 * (double)bytes) / (per * 1e-3) / 1e9; // 2 passes x read+write

    printf("N=%-5d  ms/level=%.5f  GB/s=%6.1f  maxErr=%.2e\n", N, per, gb, maxErr);

    free(h);
    free(ref);
    free(got);
    CK(cudaFree(dA));
    CK(cudaFree(dB));
  }
  return 0;
}

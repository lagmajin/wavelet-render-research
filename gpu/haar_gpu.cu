// Wavelet GPU Kernel -- 2D Haar transform benchmarks.
//
// Three kernels:
//   haar_rows / haar_cols  naive two-pass (global-memory ping-pong)
//   haar_fused             single-pass fused 2x2 kernel (reads and writes each
//                          element once, halving the memory traffic)
//   haar_fused_block       same kernel on the top-left M x M block, used for
//                          a multilevel transform
//
// Build (from a VS developer prompt or after vcvars64.bat):
//   nvcc -O3 -arch=sm_89 gpu/haar_gpu.cu -o gpu/haar_gpu.exe
// Run:
//   gpu/haar_gpu.exe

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

// Fused single-pass kernel: one thread per 2x2 input quad.
__global__ void haar_fused_block(const float *in, float *out, int N, int M) {
  int half = M >> 1;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= half * half) return;
  int r = idx / half;
  int c = idx - r * half;
  int r0 = 2 * r;
  int c0 = 2 * c;
  float a = in[r0 * N + c0];
  float b = in[r0 * N + c0 + 1];
  float cc = in[(r0 + 1) * N + c0];
  float d = in[(r0 + 1) * N + c0 + 1];
  out[r * N + c] = 0.5f * (a + b + cc + d);
  out[r * N + half + c] = 0.5f * (a - b + cc - d);
  out[(half + r) * N + c] = 0.5f * (a + b - cc - d);
  out[(half + r) * N + half + c] = 0.5f * (a - b - cc + d);
}

// Vectorized fused kernel: one thread per 2x4 input tile (two quads), using
// 128-bit float4 loads and float2 stores.
__global__ void haar_fused_vec4(const float *in, float *out, int N, int M) {
  int half = M >> 1;
  int pairs = half >> 1;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= half * pairs) return;
  int r = idx / pairs;
  int t = idx - r * pairs;
  int r0 = 2 * r;
  int c0 = 4 * t;
  const float4 top = *reinterpret_cast<const float4 *>(&in[r0 * N + c0]);
  const float4 bot = *reinterpret_cast<const float4 *>(&in[(r0 + 1) * N + c0]);
  float2 ll = make_float2(0.5f * (top.x + top.y + bot.x + bot.y), 0.5f * (top.z + top.w + bot.z + bot.w));
  float2 hd = make_float2(0.5f * (top.x - top.y + bot.x - bot.y), 0.5f * (top.z - top.w + bot.z - bot.w));
  float2 vd = make_float2(0.5f * (top.x + top.y - bot.x - bot.y), 0.5f * (top.z + top.w - bot.z - bot.w));
  float2 hh = make_float2(0.5f * (top.x - top.y - bot.x + bot.y), 0.5f * (top.z - top.w - bot.z + bot.w));
  *reinterpret_cast<float2 *>(&out[r * N + 2 * t]) = ll;
  *reinterpret_cast<float2 *>(&out[r * N + half + 2 * t]) = hd;
  *reinterpret_cast<float2 *>(&out[(half + r) * N + 2 * t]) = vd;
  *reinterpret_cast<float2 *>(&out[(half + r) * N + half + 2 * t]) = hh;
}

// Shared-memory tiled kernel: a block owns a pair of rows and a chunk of
// column pairs. Rows are transformed into shared memory, then columns are
// transformed from shared memory, so the intermediate never touches global
// memory. C is the number of column pairs per chunk; shared = 8C floats.
__global__ void haar_shared(const float *in, float *out, int N, int C) {
  extern __shared__ float smem[];
  float *A0 = smem;
  float *A1 = smem + 2 * C;
  float *B0 = smem + 4 * C;
  float *B1 = smem + 6 * C;
  int rp = blockIdx.y;      // row pair
  int q0 = blockIdx.x * C;   // first column pair of this chunk
  int r0 = 2 * rp;
  int half = N >> 1;

  for (int c = threadIdx.x; c < 2 * C; c += blockDim.x) {
    A0[c] = in[r0 * N + 2 * q0 + c];
    A1[c] = in[(r0 + 1) * N + 2 * q0 + c];
  }
  __syncthreads();

  for (int p = threadIdx.x; p < C; p += blockDim.x) {
    float x0 = A0[2 * p];
    float x1 = A0[2 * p + 1];
    float y0 = A1[2 * p];
    float y1 = A1[2 * p + 1];
    B0[p] = (x0 + x1) * S;
    B0[C + p] = (x0 - x1) * S;
    B1[p] = (y0 + y1) * S;
    B1[C + p] = (y0 - y1) * S;
  }
  __syncthreads();

  for (int j = threadIdx.x; j < C; j += blockDim.x) {
    float x0 = B0[j];
    float x1 = B1[j];
    out[rp * N + q0 + j] = (x0 + x1) * S;
    out[(half + rp) * N + q0 + j] = (x0 - x1) * S;
    float y0 = B0[C + j];
    float y1 = B1[C + j];
    out[rp * N + half + q0 + j] = (y0 + y1) * S;
    out[(half + rp) * N + half + q0 + j] = (y0 - y1) * S;
  }
}

// Host reference matching the fused kernel exactly.
static void hostFused(const float *in, float *out, int N, int M) {
  int half = M >> 1;
  for (int r = 0; r < half; r++) {
    for (int c = 0; c < half; c++) {
      int r0 = 2 * r;
      int c0 = 2 * c;
      float a = in[r0 * N + c0];
      float b = in[r0 * N + c0 + 1];
      float cc = in[(r0 + 1) * N + c0];
      float d = in[(r0 + 1) * N + c0 + 1];
      out[r * N + c] = 0.5f * (a + b + cc + d);
      out[r * N + half + c] = 0.5f * (a - b + cc - d);
      out[(half + r) * N + c] = 0.5f * (a + b - cc - d);
      out[(half + r) * N + half + c] = 0.5f * (a - b - cc + d);
    }
  }
}

template <typename F>
static float timeMs(F launch, int reps) {
  launch();
  float best = 1e30f;
  for (int batch = 0; batch < 3; batch++) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < reps; i++) launch();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    best = fmin(best, ms / reps);
  }
  return best;
}

int main() {
  const int sizes[] = {512, 1024, 2048, 4096};
  const int reps = 100;
  const int threads = 256;

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  printf("device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

  for (int si = 0; si < 4; si++) {
    int N = sizes[si];
    size_t count = (size_t)N * N;
    size_t bytes = count * sizeof(float);
    float *h = (float *)malloc(bytes);
    float *ref = (float *)malloc(bytes);
    for (size_t i = 0; i < count; i++) h[i] = (float)((i * 2654435761u) % 1000) / 1000.0f;

    float *dA, *dB;
    CK(cudaMalloc(&dA, bytes));
    CK(cudaMalloc(&dB, bytes));
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));

    int blocksHalf = (int)((count / 2 + threads - 1) / threads);
    int blocksQuarter = (int)((count / 4 + threads - 1) / threads);

    // ---- naive two-pass, one level ----
    float naive = timeMs([&] {
      haar_rows<<<blocksHalf, threads>>>(dA, dB, N);
      haar_cols<<<blocksHalf, threads>>>(dB, dA, N);
    }, reps);
    CK(cudaDeviceSynchronize());

    // ---- fused single-pass, one level ----
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float fused = timeMs([&] {
      haar_fused_block<<<blocksQuarter, threads>>>(dA, dB, N, N);
    }, reps);
    CK(cudaDeviceSynchronize());
    // correctness
    hostFused(h, ref, N, N);
    float *got = (float *)malloc(bytes);
    CK(cudaMemcpy(got, dB, bytes, cudaMemcpyDeviceToHost));
    double maxErrFused = 0;
    for (size_t i = 0; i < count; i++) maxErrFused = fmax(maxErrFused, fabs((double)ref[i] - got[i]));

    // ---- float4 vectorized fused, one level ----
    int blocksVec = (int)((count / 8 + threads - 1) / threads);
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float vec4 = timeMs([&] {
      haar_fused_vec4<<<blocksVec, threads>>>(dA, dB, N, N);
    }, reps);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got, dB, bytes, cudaMemcpyDeviceToHost));
    double maxErrVec4 = 0;
    for (size_t i = 0; i < count; i++) maxErrVec4 = fmax(maxErrVec4, fabs((double)ref[i] - got[i]));

    // ---- shared-memory tiled, one level ----
    int C = 256;
    dim3 gridShared((N / 2 + C - 1) / C, N / 2);
    size_t sharedBytes = 8 * C * sizeof(float);
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float sharedTile = timeMs([&] {
      haar_shared<<<gridShared, threads, sharedBytes>>>(dA, dB, N, C);
    }, reps);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got, dB, bytes, cudaMemcpyDeviceToHost));
    double maxErrShared = 0;
    for (size_t i = 0; i < count; i++) maxErrShared = fmax(maxErrShared, fabs((double)ref[i] - got[i]));

    // ---- fused multilevel (vectorized) ----
    int levels = 0;
    for (int M = N; M >= 4; M >>= 1) levels++;
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float multi = timeMs([&] {
      for (int M = N; M >= 4; M >>= 1) {
        int h2 = (M >> 1) * (M >> 1);
        int bl = (h2 / 2 + threads - 1) / threads;
        haar_fused_vec4<<<bl, threads>>>(dA, dB, N, M);
        cudaMemcpy2DAsync(dA, N * sizeof(float), dB, N * sizeof(float), M * sizeof(float), M, cudaMemcpyDeviceToDevice);
      }
    }, reps);
    CK(cudaDeviceSynchronize());
    // correctness of the multilevel transform: one fresh run, not the timed loop
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    for (int Mm = N; Mm >= 4; Mm >>= 1) {
      int h2 = (Mm >> 1) * (Mm >> 1);
      int bl = (h2 / 2 + threads - 1) / threads;
      haar_fused_vec4<<<bl, threads>>>(dA, dB, N, Mm);
      CK(cudaMemcpy2D(dA, N * sizeof(float), dB, N * sizeof(float), Mm * sizeof(float), Mm, cudaMemcpyDeviceToDevice));
    }
    CK(cudaDeviceSynchronize());
    float *hMulti = (float *)malloc(bytes);
    for (size_t i = 0; i < count; i++) hMulti[i] = h[i];
    for (int M = N; M >= 4; M >>= 1) {
      hostFused(hMulti, ref, N, M);
      for (int r = 0; r < M; r++) for (int c = 0; c < M; c++) hMulti[r * N + c] = ref[r * N + c];
    }
    CK(cudaMemcpy(got, dA, bytes, cudaMemcpyDeviceToHost));
    double maxErrMulti = 0;
    for (size_t i = 0; i < count; i++) maxErrMulti = fmax(maxErrMulti, fabs((double)hMulti[i] - got[i]));

    double gbVec4 = (2.0 * (double)bytes) / (vec4 * 1e-3) / 1e9; // read + write once
    printf("N=%-4d naive_ms=%.5f fused_ms=%.5f vec4_ms=%.5f shared_ms=%.5f multi_ms=%.5f vec4_GBps=%6.1f maxErrVec4=%.2e maxErrShared=%.2e maxErrMulti=%.2e\n",
           N, naive, fused, vec4, sharedTile, multi, gbVec4, maxErrVec4, maxErrShared, maxErrMulti);

    free(h);
    free(ref);
    free(got);
    free(hMulti);
    CK(cudaFree(dA));
    CK(cudaFree(dB));
  }
  return 0;
}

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
#include <limits>

static double checkedAbsError(float expected, float actual) {
  if (!std::isfinite(expected) || !std::isfinite(actual))
    return std::numeric_limits<double>::infinity();
  return std::fabs((double)expected - actual);
}

struct ErrorMetrics {
  double maxAbs, relativeL2;
  size_t nonfinite;
};

static ErrorMetrics errorMetrics(const float *expected, const float *actual, size_t count) {
  double maxAbs = 0, e2 = 0, r2 = 0;
  size_t nonfinite = 0;
  for (size_t i = 0; i < count; ++i) {
    double e = checkedAbsError(expected[i], actual[i]);
    if (!std::isfinite(e)) { ++nonfinite; continue; }
    maxAbs = std::fmax(maxAbs, e);
    e2 += e * e;
    r2 += (double)expected[i] * expected[i];
  }
  double inf = std::numeric_limits<double>::infinity();
  double relativeL2 = nonfinite ? inf : (r2 > 0 ? std::sqrt(e2 / r2) : (e2 == 0 ? 0 : inf));
  return {nonfinite ? inf : maxAbs, relativeL2, nonfinite};
}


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

// Fully vectorized fused kernel: one thread per 2x8 input tile (four quads),
// with float4 loads and float4 stores in all four output quadrants.
__global__ void haar_fused_vec4io(const float *in, float *out, int N, int M) {
  int half = M >> 1;
  int groups = half >> 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= half * groups) return;
  int r = idx / groups;
  int t = idx - r * groups;
  int r0 = 2 * r;
  int c0 = 8 * t;
  const float4 top0 = *reinterpret_cast<const float4 *>(&in[r0 * N + c0]);
  const float4 top1 = *reinterpret_cast<const float4 *>(&in[r0 * N + c0 + 4]);
  const float4 bot0 = *reinterpret_cast<const float4 *>(&in[(r0 + 1) * N + c0]);
  const float4 bot1 = *reinterpret_cast<const float4 *>(&in[(r0 + 1) * N + c0 + 4]);
  const float top[8] = {top0.x, top0.y, top0.z, top0.w, top1.x, top1.y, top1.z, top1.w};
  const float bot[8] = {bot0.x, bot0.y, bot0.z, bot0.w, bot1.x, bot1.y, bot1.z, bot1.w};
  float llA[4];
  float hdA[4];
  float vdA[4];
  float hhA[4];
  for (int q = 0; q < 4; q++) {
    float a = top[2 * q];
    float b = top[2 * q + 1];
    float cc = bot[2 * q];
    float d = bot[2 * q + 1];
    llA[q] = 0.5f * (a + b + cc + d);
    hdA[q] = 0.5f * (a - b + cc - d);
    vdA[q] = 0.5f * (a + b - cc - d);
    hhA[q] = 0.5f * (a - b - cc + d);
  }
  const float4 ll = make_float4(llA[0], llA[1], llA[2], llA[3]);
  const float4 hd = make_float4(hdA[0], hdA[1], hdA[2], hdA[3]);
  const float4 vd = make_float4(vdA[0], vdA[1], vdA[2], vdA[3]);
  const float4 hh = make_float4(hhA[0], hhA[1], hhA[2], hhA[3]);
  *reinterpret_cast<float4 *>(&out[r * N + 4 * t]) = ll;
  *reinterpret_cast<float4 *>(&out[r * N + half + 4 * t]) = hd;
  *reinterpret_cast<float4 *>(&out[(half + r) * N + 4 * t]) = vd;
  *reinterpret_cast<float4 *>(&out[(half + r) * N + half + 4 * t]) = hh;
}

// Split-output fused kernel: LL goes to outLL (top-left of the M/2 block) and
// the three detail quadrants go to outDetail. This lets a multilevel transform
// ping-pong the LL between two buffers while every detail is written once to
// its final place, with no per-level copy.
__global__ void haar_fused_split(const float *in, float *outLL, float *outDetail, int N, int M) {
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
  outLL[r * N + c] = 0.5f * (a + b + cc + d);
  outDetail[r * N + half + c] = 0.5f * (a - b + cc - d);
  outDetail[(half + r) * N + c] = 0.5f * (a + b - cc - d);
  outDetail[(half + r) * N + half + c] = 0.5f * (a - b - cc + d);
}

// Vectorized split kernel: one thread per 2x8 tile (four quads), float4 loads
// and float4 stores for LL and for every detail quadrant.
__global__ void haar_split_vec4(const float *in, float *outLL, float *outDetail, int N, int M) {
  int half = M >> 1;
  int groups = half >> 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= half * groups) return;
  int r = idx / groups;
  int t = idx - r * groups;
  int r0 = 2 * r;
  int c0 = 8 * t;
  const float4 top0 = *reinterpret_cast<const float4 *>(&in[r0 * N + c0]);
  const float4 top1 = *reinterpret_cast<const float4 *>(&in[r0 * N + c0 + 4]);
  const float4 bot0 = *reinterpret_cast<const float4 *>(&in[(r0 + 1) * N + c0]);
  const float4 bot1 = *reinterpret_cast<const float4 *>(&in[(r0 + 1) * N + c0 + 4]);
  const float top[8] = {top0.x, top0.y, top0.z, top0.w, top1.x, top1.y, top1.z, top1.w};
  const float bot[8] = {bot0.x, bot0.y, bot0.z, bot0.w, bot1.x, bot1.y, bot1.z, bot1.w};
  float llA[4];
  float hdA[4];
  float vdA[4];
  float hhA[4];
  for (int q = 0; q < 4; q++) {
    float a = top[2 * q];
    float b = top[2 * q + 1];
    float cc = bot[2 * q];
    float d = bot[2 * q + 1];
    llA[q] = 0.5f * (a + b + cc + d);
    hdA[q] = 0.5f * (a - b + cc - d);
    vdA[q] = 0.5f * (a + b - cc - d);
    hhA[q] = 0.5f * (a - b - cc + d);
  }
  *reinterpret_cast<float4 *>(&outLL[r * N + 4 * t]) = make_float4(llA[0], llA[1], llA[2], llA[3]);
  *reinterpret_cast<float4 *>(&outDetail[r * N + half + 4 * t]) = make_float4(hdA[0], hdA[1], hdA[2], hdA[3]);
  *reinterpret_cast<float4 *>(&outDetail[(half + r) * N + 4 * t]) = make_float4(vdA[0], vdA[1], vdA[2], vdA[3]);
  *reinterpret_cast<float4 *>(&outDetail[(half + r) * N + half + 4 * t]) = make_float4(hhA[0], hhA[1], hhA[2], hhA[3]);
}

// Daubechies-2 fused kernel: one thread per 2x2 output quad, gathering the
// 4x4 input neighbourhood (halo) in a single pass. Compared with the Haar
// fused kernel to measure the cost of the wider stencil.
__constant__ float D4H[4] = {0.4829629131445341f, 0.8365163037378079f, 0.2241438680420134f, -0.1294095225512604f};
__constant__ float D4G[4] = {-0.1294095225512604f, -0.2241438680420134f, 0.8365163037378079f, -0.4829629131445341f};

__global__ void haar_d4_fused_block(const float *in, float *out, int N, int M) {
  int half = M >> 1;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= half * half) return;
  int r = idx / half;
  int c = idx - r * half;
  int r0 = 2 * r;
  int c0 = 2 * c;
  float xa[4][4];
  for (int dy = 0; dy < 4; dy++) {
    int yy = ((r0 + dy) % N + N) % N;
    for (int k = 0; k < 4; k++) {
      int xx = ((c0 + k) % N + N) % N;
      xa[dy][k] = in[yy * N + xx];
    }
  }
  float ax[4];
  float dx[4];
  for (int dy = 0; dy < 4; dy++) {
    float sa = 0;
    float sd = 0;
    for (int k = 0; k < 4; k++) {
      sa += D4H[k] * xa[dy][k];
      sd += D4G[k] * xa[dy][k];
    }
    ax[dy] = sa;
    dx[dy] = sd;
  }
  float ll = 0, lh = 0, hl = 0, hh = 0;
  for (int k = 0; k < 4; k++) {
    ll += D4H[k] * ax[k];
    lh += D4G[k] * ax[k];
    hl += D4H[k] * dx[k];
    hh += D4G[k] * dx[k];
  }
  out[r * N + c] = ll;
  out[r * N + half + c] = hl;
  out[(half + r) * N + c] = lh;
  out[(half + r) * N + half + c] = hh;
}

// D4 split kernel: LL to outLL, the three detail quadrants to outDetail.
__global__ void d4_split(const float *in, float *outLL, float *outDetail, int N, int M) {
  int half = M >> 1;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= half * half) return;
  int r = idx / half;
  int c = idx - r * half;
  int r0 = 2 * r;
  int c0 = 2 * c;
  float xa[4][4];
  for (int dy = 0; dy < 4; dy++) {
    int yy = (r0 + dy) % M;
    for (int k = 0; k < 4; k++) xa[dy][k] = in[yy * N + ((c0 + k) % M)];
  }
  float ax[4];
  float dx[4];
  for (int dy = 0; dy < 4; dy++) {
    float sa = 0;
    float sd = 0;
    for (int k = 0; k < 4; k++) {
      sa += D4H[k] * xa[dy][k];
      sd += D4G[k] * xa[dy][k];
    }
    ax[dy] = sa;
    dx[dy] = sd;
  }
  float ll = 0, lh = 0, hl = 0, hh = 0;
  for (int k = 0; k < 4; k++) {
    ll += D4H[k] * ax[k];
    lh += D4G[k] * ax[k];
    hl += D4H[k] * dx[k];
    hh += D4G[k] * dx[k];
  }
  outLL[r * N + c] = ll;
  outDetail[r * N + half + c] = hl;
  outDetail[(half + r) * N + c] = lh;
  outDetail[(half + r) * N + half + c] = hh;
}

// Host reference for the 2D D4 transform (rows then columns).
static void hostD4Block(const float *in, float *out, int N, int M) {
  const double h[4] = {0.4829629131445341, 0.8365163037378079, 0.2241438680420134, -0.1294095225512604};
  const double g[4] = {-0.1294095225512604, -0.2241438680420134, 0.8365163037378079, -0.4829629131445341};
  const int half = M / 2;
  double *tmp = (double *)malloc((size_t)N * N * sizeof(double));
  for (int y = 0; y < M; y++) {
    for (int n = 0; n < half; n++) {
      double sa = 0, sd = 0;
      for (int k = 0; k < 4; k++) {
        double v = in[y * N + ((2 * n + k) % M)];
        sa += h[k] * v;
        sd += g[k] * v;
      }
      tmp[y * N + n] = sa;
      tmp[y * N + half + n] = sd;
    }
  }
  for (int x = 0; x < M; x++) {
    for (int n = 0; n < half; n++) {
      double sa = 0, sd = 0;
      for (int k = 0; k < 4; k++) {
        double v = tmp[((2 * n + k) % M) * N + x];
        sa += h[k] * v;
        sd += g[k] * v;
      }
      out[n * N + x] = (float)sa;
      out[(half + n) * N + x] = (float)sd;
    }
  }
  free(tmp);
}

static void hostD4(const float *in, float *out, int N) { hostD4Block(in, out, N, N); }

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

static bool testErrorMetrics() {
  const float expected[] = {3, 4}, actual[] = {3, 3};
  const float invalid[] = {3, std::numeric_limits<float>::quiet_NaN()};
  const float zero[] = {0, 0};
  ErrorMetrics good = errorMetrics(expected, actual, 2);
  ErrorMetrics bad = errorMetrics(expected, invalid, 2);
  ErrorMetrics noReference = errorMetrics(zero, actual, 2);
  return good.maxAbs == 1 && std::fabs(good.relativeL2 - 0.2) < 1e-12 &&
         good.nonfinite == 0 && bad.nonfinite == 1 && std::isinf(bad.maxAbs) &&
         std::isinf(bad.relativeL2) && std::isinf(noReference.relativeL2);
}

int main() {
  if (!testErrorMetrics()) {
    std::fprintf(stderr, "Error metric self-test failed\n");
    return 1;
  }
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

    float *dA, *dB, *dC, *dD;
    CK(cudaMalloc(&dA, bytes));
    CK(cudaMalloc(&dB, bytes));
    CK(cudaMalloc(&dC, bytes));
    CK(cudaMalloc(&dD, bytes));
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
    for (size_t i = 0; i < count; i++) maxErrFused = fmax(maxErrFused, checkedAbsError(ref[i], got[i]));

    // ---- Daubechies-2 fused (4x4 halo), one level ----
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float d4ms = timeMs([&] {
      haar_d4_fused_block<<<blocksQuarter, threads>>>(dA, dB, N, N);
    }, reps);
    CK(cudaDeviceSynchronize());
    float *refD4 = (float *)malloc(bytes);
    hostD4(h, refD4, N);
    CK(cudaMemcpy(got, dB, bytes, cudaMemcpyDeviceToHost));
    double maxErrD4 = 0;
    for (size_t i = 0; i < count; i++) maxErrD4 = fmax(maxErrD4, checkedAbsError(refD4[i], got[i]));
    free(refD4);

    // ---- float4 vectorized fused, one level ----
    int blocksVec = (int)((count / 8 + threads - 1) / threads);
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float vec4 = timeMs([&] {
      haar_fused_vec4<<<blocksVec, threads>>>(dA, dB, N, N);
    }, reps);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got, dB, bytes, cudaMemcpyDeviceToHost));
    double maxErrVec4 = 0;
    for (size_t i = 0; i < count; i++) maxErrVec4 = fmax(maxErrVec4, checkedAbsError(ref[i], got[i]));

    // ---- fully vectorized fused (float4 loads and stores), one level ----
    int blocksVecIO = (int)((count / 16 + threads - 1) / threads);
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float vec4io = timeMs([&] {
      haar_fused_vec4io<<<blocksVecIO, threads>>>(dA, dB, N, N);
    }, reps);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got, dB, bytes, cudaMemcpyDeviceToHost));
    double maxErrVec4io = 0;
    for (size_t i = 0; i < count; i++) maxErrVec4io = fmax(maxErrVec4io, checkedAbsError(ref[i], got[i]));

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
    for (size_t i = 0; i < count; i++) maxErrShared = fmax(maxErrShared, checkedAbsError(ref[i], got[i]));

    // ---- fused multilevel (vectorized) ----
    int levels = 0;
    for (int M = N; M >= 4; M >>= 1) levels++;
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float multi = timeMs([&] {
      for (int M = N; M >= 4; M >>= 1) {
        if (M >= 8) {
          int half = M >> 1;
          int need = half * (half >> 2);
          int bl = (need + threads - 1) / threads;
          haar_fused_vec4io<<<bl, threads>>>(dA, dB, N, M);
        } else {
          int h2 = (M >> 1) * (M >> 1);
          int bl = (h2 + threads - 1) / threads;
          haar_fused_block<<<bl, threads>>>(dA, dB, N, M);
        }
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
    for (size_t i = 0; i < count; i++) maxErrMulti = fmax(maxErrMulti, checkedAbsError(hMulti[i], got[i]));

    // ---- ping-pong multilevel: scalar vs vectorized split kernel ----
    float multiPP = 0;
    float multiPPV = 0;
    for (int variant = 0; variant < 2; variant++) {
      CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
      float t = timeMs([&] {
        float *src = dA;
        float *dst = dB;
        for (int M = N; M >= 4; M >>= 1) {
          int h2 = (M >> 1) * (M >> 1);
          if (variant == 1 && M >= 8) {
            int need = h2 / 2;
            int bl = (need + threads - 1) / threads;
            haar_split_vec4<<<bl, threads>>>(src, dst, dC, N, M);
          } else {
            int bl = (h2 + threads - 1) / threads;
            haar_fused_split<<<bl, threads>>>(src, dst, dC, N, M);
          }
          float *tmp = src;
          src = dst;
          dst = tmp;
        }
        cudaMemcpy2DAsync(dC, N * sizeof(float), src, N * sizeof(float), 2 * sizeof(float), 2, cudaMemcpyDeviceToDevice);
      }, reps);
      CK(cudaDeviceSynchronize());
      if (variant == 0) multiPP = t;
      else multiPPV = t;
    }
    // Validate each timed ping-pong variant independently.
    double maxErrMultiPP = 0, maxErrMultiPPV = 0;
    for (int variant = 0; variant < 2; ++variant) {
      CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
      float *src = dA, *dst = dB;
      for (int Mm = N; Mm >= 4; Mm >>= 1) {
        int h2 = (Mm >> 1) * (Mm >> 1);
        if (variant == 1 && Mm >= 8) {
          int bl = (h2 / 2 + threads - 1) / threads;
          haar_split_vec4<<<bl, threads>>>(src, dst, dC, N, Mm);
        } else {
          int bl = (h2 + threads - 1) / threads;
          haar_fused_split<<<bl, threads>>>(src, dst, dC, N, Mm);
        }
        float *tmp = src; src = dst; dst = tmp;
      }
      CK(cudaMemcpy2D(dC, N * sizeof(float), src, N * sizeof(float), 2 * sizeof(float), 2, cudaMemcpyDeviceToDevice));
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(got, dC, bytes, cudaMemcpyDeviceToHost));
      double error = errorMetrics(hMulti, got, count).maxAbs;
      if (variant == 0) maxErrMultiPP = error;
      else maxErrMultiPPV = error;
    }

    // ---- ping-pong multilevel with the D4 split kernel ----
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    float multiPPD4 = timeMs([&] {
      float *src = dA;
      float *dst = dB;
      for (int M = N; M >= 4; M >>= 1) {
        int h2 = (M >> 1) * (M >> 1);
        int bl = (h2 + threads - 1) / threads;
        d4_split<<<bl, threads>>>(src, dst, dC, N, M);
        float *tmp = src;
        src = dst;
        dst = tmp;
      }
      cudaMemcpy2DAsync(dC, N * sizeof(float), src, N * sizeof(float), 2 * sizeof(float), 2, cudaMemcpyDeviceToDevice);
    }, reps);
    CK(cudaDeviceSynchronize());
    // correctness of the D4 multilevel transform
    double maxErrMultiPPD4 = 0, relL2MultiPPD4 = 0;
    CK(cudaMemcpy(dA, h, bytes, cudaMemcpyHostToDevice));
    {
      float *src = dA;
      float *dst = dB;
      for (int Mm = N; Mm >= 4; Mm >>= 1) {
        int h2 = (Mm >> 1) * (Mm >> 1);
        int bl = (h2 + threads - 1) / threads;
        d4_split<<<bl, threads>>>(src, dst, dC, N, Mm);
        float *tmp = src;
        src = dst;
        dst = tmp;
      }
      CK(cudaMemcpy2D(dC, N * sizeof(float), src, N * sizeof(float), 2 * sizeof(float), 2, cudaMemcpyDeviceToDevice));
    }
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got, dC, bytes, cudaMemcpyDeviceToHost));
    {
      float *hMultiD4 = (float *)malloc(bytes);
      for (size_t i = 0; i < count; i++) hMultiD4[i] = h[i];
      for (int M = N; M >= 4; M >>= 1) {
        hostD4Block(hMultiD4, ref, N, M);
        for (int r = 0; r < M; r++) for (int c = 0; c < M; c++) hMultiD4[r * N + c] = ref[r * N + c];
      }
      ErrorMetrics d4Errors = errorMetrics(hMultiD4, got, count);
      maxErrMultiPPD4 = d4Errors.maxAbs;
      relL2MultiPPD4 = d4Errors.relativeL2;
      free(hMultiD4);
    }

    double gbVec4 = (2.0 * (double)bytes) / (vec4io * 1e-3) / 1e9; // read + write once
    printf("N=%-4d naive_ms=%.5f fused_ms=%.5f d4_ms=%.5f vec4_ms=%.5f vec4io_ms=%.5f shared_ms=%.5f multi_ms=%.5f multipp_ms=%.5f multippv_ms=%.5f multippd4_ms=%.5f vec4io_GBps=%6.1f maxErrVec4=%.2e maxErrVec4io=%.2e maxErrShared=%.2e maxErrMulti=%.2e maxErrMultiPP=%.2e maxErrMultiPPV=%.2e maxErrD4=%.2e maxErrMultiPPD4=%.2e relL2MultiPPD4=%.2e\n",
           N, naive, fused, d4ms, vec4, vec4io, sharedTile, multi, multiPP, multiPPV, multiPPD4, gbVec4, maxErrVec4, maxErrVec4io, maxErrShared, maxErrMulti, maxErrMultiPP, maxErrMultiPPV, maxErrD4, maxErrMultiPPD4, relL2MultiPPD4);
    CK(cudaFree(dA));
    CK(cudaFree(dB));
    CK(cudaFree(dC));
    CK(cudaFree(dD));
  }
  return 0;
}

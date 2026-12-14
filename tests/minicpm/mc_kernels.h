// mc_kernels.h - the MiniCPM M1 test's own small kernels: norms, rotary, dense causal attention and the
// elementwise steps of docs/minicpm/02. Plain launch functions (no <expected>: nvcc compiles C++20).
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace fp4::mc {

inline constexpr int kH = 2048, kLayers = 40, kVocab = 248144;
inline constexpr int kExperts = 256, kTopK = 8, kInter = 512;
inline constexpr int kQHeads = 16, kKvHeads = 2, kDim = 256;
inline constexpr int kQkv = 8192, kValue = 4096, kQg = 8192, kKv = 512, kOut = 4096;
inline constexpr int kCells = 8192;   // dense attention is correct to this many cells (M1)
inline constexpr int kDecode = 16;    // greedy tokens after the prompt

// y[r][w] = x[r][w] / sqrt(mean(x[r]^2) + 1e-6) * (1 + gain[i]). Double accumulation, as the reference.
cudaError_t rmsnorm(const float* x, const uint16_t* gain, float* y, int rows, int w, cudaStream_t s);
// h += y (n elements).
cudaError_t add(float* h, const float* y, size_t n, cudaStream_t s);
// hs = silu(g) * u (n elements).
cudaError_t silu_mul(const float* g, const float* u, float* hs, size_t n, cudaStream_t s);
// h[row] += sigmoid(z[row]) * s (rows x w, one scalar gate per row).
cudaError_t scale_add(float* h, const float* sc, const float* z, int rows, int w, cudaStream_t st);
// y[rows[e]] += w * se[e] for e < nrows (one expert's rows, width ld).
cudaError_t scatter_wadd(float* y, const int* rows, const float* se, float w, int nrows, int ld, cudaStream_t s);
// out[e] = x[idx[e]] (gather of rows, width w).
cudaError_t gather(float* out, const float* x, const int* idx, int nrows, int w, cudaStream_t s);
// Per row: q heads RMSNorm + rotary, gate copy; k heads RMSNorm + rotary; v copy. K/V go straight into the
// cache at cells [t0 + t]. inv: 32 double rotary frequencies (1e7^(-i/32)).
cudaError_t qk_norm_rope(const float* qg, const float* k, const float* v, const uint16_t* qn,
                          const uint16_t* kn, const double* inv, float* Q, float* gate, float* Kc, float* Vc,
                          int t0, int n, cudaStream_t s);
// Dense causal attention over all cells: CTA (t, h) reads Q[t][h] and attends cells [0, t0+t] of kv head h/8
// (scale 0.0625, float32 softmax, weighted sum). Double accumulation, as the reference.
cudaError_t attn(const float* Q, const float* Kc, const float* Vc, float* O, int t0, int n, cudaStream_t s);
// u = o * sigmoid(gate) (n elements).
cudaError_t gate_mul(const float* o, const float* gate, float* u, size_t n, cudaStream_t s);

}   // namespace fp4::mc

// mc_kernels.cu - the MiniCPM M1 test's own small kernels (mc_kernels.h): norms, rotary, dense causal
// attention and the elementwise steps of docs/minicpm/02. Products are the engine's kern::prod_rows; the
// Gated DeltaNet recurrence is the engine's gdn::chunk.
#include "tests/minicpm/mc_kernels.h"

namespace fp4::mc {
namespace {

__device__ __forceinline__ float bf16(uint16_t b) { return __uint_as_float((unsigned)b << 16); }

__global__ void rmsnorm_kernel(const float* __restrict__ x, const uint16_t* __restrict__ gain,
                               float* __restrict__ y, int rows, int w) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    double ss = 0;
    for (int i = threadIdx.x; i < w; i += blockDim.x) {
        const double v = x[(size_t)r * w + i];
        ss += v * v;
    }
    __shared__ double sh[256];
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    const double inv = 1.0 / sqrt(sh[0] / w + 1e-6);
    for (int i = threadIdx.x; i < w; i += blockDim.x)
        y[(size_t)r * w + i] = (float)(x[(size_t)r * w + i] * inv * (1.0 + bf16(gain[i])));
}

__global__ void add_kernel(float* __restrict__ h, const float* __restrict__ y, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) h[i] += y[i];
}

__global__ void silu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u,
                                float* __restrict__ hs, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float gv = g[i];
        hs[i] = gv / (1.f + expf(-gv)) * u[i];
    }
}

__global__ void scale_add_kernel(float* __restrict__ h, const float* __restrict__ s, const float* __restrict__ z,
                                 int rows, int w) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const float a = 1.f / (1.f + expf(-z[r]));
    for (int i = threadIdx.x; i < w; i += blockDim.x) h[(size_t)r * w + i] += a * s[(size_t)r * w + i];
}

__global__ void scatter_wadd_kernel(float* __restrict__ y, const int* __restrict__ rows,
                                    const float* __restrict__ se, float w, int nrows, int ld) {
    const int e = blockIdx.x;
    if (e >= nrows) return;
    float* d = y + (size_t)rows[e] * ld;
    const float* s = se + (size_t)e * ld;
    for (int i = threadIdx.x; i < ld; i += blockDim.x) d[i] += w * s[i];
}

__global__ void gather_kernel(float* __restrict__ out, const float* __restrict__ x, const int* __restrict__ idx,
                              int nrows, int w) {
    const int e = blockIdx.x;
    if (e >= nrows) return;
    const float* s = x + (size_t)idx[e] * w;
    float* d = out + (size_t)e * w;
    for (int i = threadIdx.x; i < w; i += blockDim.x) d[i] = s[i];
}

__global__ void qk_norm_rope_kernel(const float* __restrict__ qg, const float* __restrict__ k,
                                    const float* __restrict__ v, const uint16_t* __restrict__ qn,
                                    const uint16_t* __restrict__ kn, const double* __restrict__ inv,
                                    float* __restrict__ Q, float* __restrict__ gate, float* __restrict__ Kc,
                                    float* __restrict__ Vc, int t0, int n) {
    const int t = blockIdx.x;
    if (t >= n) return;
    const int pos = t0 + t;
    const float* qrow = qg + (size_t)t * kQg;
    float* Qrow = Q + (size_t)t * kQHeads * kDim;
    float* grow = gate + (size_t)t * kOut;
    for (int hd = threadIdx.x; hd < kQHeads; hd += blockDim.x) {
        // q_proj is 2x wide per head: head h owns [h*512, h*512+512), query first, gate second.
        const float* qh = qrow + (size_t)hd * 2 * kDim;
        const float* gh = qh + kDim;
        double ss = 0;
        for (int d = 0; d < kDim; ++d) {
            const double x = qh[d];
            ss += x * x;
        }
        const float ir = (float)(1.0 / sqrt(ss / kDim + 1e-6));
        for (int i = 0; i < 32; ++i) {
            const float c = (float)cos(pos * inv[i]), s = (float)sin(pos * inv[i]);
            const float a = qh[i] * ir * (1.f + bf16(qn[i])), b = qh[i + 32] * ir * (1.f + bf16(qn[i + 32]));
            Qrow[(size_t)hd * kDim + i] = a * c - b * s;
            Qrow[(size_t)hd * kDim + i + 32] = b * c + a * s;
        }
        for (int d = 64; d < kDim; ++d) Qrow[(size_t)hd * kDim + d] = qh[d] * ir * (1.f + bf16(qn[d]));
        for (int d = 0; d < kDim; ++d) grow[(size_t)hd * kDim + d] = gh[d];
    }
    const float* krow = k + (size_t)t * kKv;
    float* Kcrow = Kc + (size_t)(t0 + t) * kKv;
    for (int hd = threadIdx.x; hd < kKvHeads; hd += blockDim.x) {
        const float* kh = krow + (size_t)hd * kDim;
        double ss = 0;
        for (int d = 0; d < kDim; ++d) {
            const double x = kh[d];
            ss += x * x;
        }
        const float ir = (float)(1.0 / sqrt(ss / kDim + 1e-6));
        for (int i = 0; i < 32; ++i) {
            const float c = (float)cos(pos * inv[i]), s = (float)sin(pos * inv[i]);
            const float a = kh[i] * ir * (1.f + bf16(kn[i])), b = kh[i + 32] * ir * (1.f + bf16(kn[i + 32]));
            Kcrow[(size_t)hd * kDim + i] = a * c - b * s;
            Kcrow[(size_t)hd * kDim + i + 32] = b * c + a * s;
        }
        for (int d = 64; d < kDim; ++d) Kcrow[(size_t)hd * kDim + d] = kh[d] * ir * (1.f + bf16(kn[d]));
    }
    for (size_t i = threadIdx.x; i < (size_t)kKv; i += blockDim.x)
        Vc[(size_t)(t0 + t) * kKv + i] = v[(size_t)t * kKv + i];
}

__global__ void attn_kernel(const float* __restrict__ Q, const float* __restrict__ Kc,
                            const float* __restrict__ Vc, float* __restrict__ O, int t0, int n) {
    const int t = blockIdx.x / kQHeads, h = blockIdx.x % kQHeads;
    if (t >= n) return;
    const int T = t0 + t + 1, kh = h >> 3, B = blockDim.x, tid = threadIdx.x;
    const float* q = Q + ((size_t)t * kQHeads + h) * kDim;
    __shared__ double red[256];
    __shared__ double gg;
    double mx = -1e300;
    for (int j = tid; j < T; j += B) {
        const float* kj = Kc + ((size_t)j * kKvHeads + kh) * kDim;
        double s = 0;
        for (int d = 0; d < kDim; ++d) s += (double)q[d] * kj[d];
        mx = fmax(mx, 0.0625 * s);
    }
    red[tid] = mx;
    __syncthreads();
    for (int s = B >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = fmax(red[tid], red[tid + s]);
        __syncthreads();
    }
    if (tid == 0) gg = red[0];
    __syncthreads();
    const double mxv = gg;
    double sum = 0;
    for (int j = tid; j < T; j += B) {
        const float* kj = Kc + ((size_t)j * kKvHeads + kh) * kDim;
        double s = 0;
        for (int d = 0; d < kDim; ++d) s += (double)q[d] * kj[d];
        sum += exp(0.0625 * s - mxv);
    }
    red[tid] = sum;
    __syncthreads();
    for (int s = B >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) gg = red[0];
    __syncthreads();
    const double inv = 1.0 / gg;
    __shared__ double wj[256];
    float* o = O + ((size_t)t * kQHeads + h) * kDim;
    for (int d = tid; d < kDim; d += B) o[d] = 0;
    for (int j0 = 0; j0 < T; j0 += B) {
        const int jn = j0 + B < T ? B : T - j0;
        if (tid < jn) {
            const float* kj = Kc + ((size_t)(j0 + tid) * kKvHeads + kh) * kDim;
            double s = 0;
            for (int d = 0; d < kDim; ++d) s += (double)q[d] * kj[d];
            wj[tid] = exp(0.0625 * s - mxv) * inv;
        }
        __syncthreads();
        for (int d = tid; d < kDim; d += B) {
            double a = o[d];
            for (int j = 0; j < jn; ++j) a += wj[j] * Vc[((size_t)(j0 + j) * kKvHeads + kh) * kDim + d];
            o[d] = (float)a;
        }
        __syncthreads();
    }
}

__global__ void gate_mul_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                float* __restrict__ u, size_t n) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        u[i] = o[i] / (1.f + expf(-gate[i]));
}

}   // namespace

cudaError_t rmsnorm(const float* x, const uint16_t* gain, float* y, int rows, int w, cudaStream_t s) {
    rmsnorm_kernel<<<rows, 256, 0, s>>>(x, gain, y, rows, w);
    return cudaGetLastError();
}

cudaError_t add(float* h, const float* y, size_t n, cudaStream_t s) {
    if (!n) return cudaSuccess;
    add_kernel<<<(n + 255) / 256, 256, 0, s>>>(h, y, n);
    return cudaGetLastError();
}

cudaError_t silu_mul(const float* g, const float* u, float* hs, size_t n, cudaStream_t s) {
    silu_mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(g, u, hs, n);
    return cudaGetLastError();
}

cudaError_t scale_add(float* h, const float* sc, const float* z, int rows, int w, cudaStream_t st) {
    scale_add_kernel<<<rows, 256, 0, st>>>(h, sc, z, rows, w);
    return cudaGetLastError();
}

cudaError_t scatter_wadd(float* y, const int* rows, const float* se, float w, int nrows, int ld,
                         cudaStream_t s) {
    scatter_wadd_kernel<<<nrows, 256, 0, s>>>(y, rows, se, w, nrows, ld);
    return cudaGetLastError();
}

cudaError_t gather(float* out, const float* x, const int* idx, int nrows, int w, cudaStream_t s) {
    gather_kernel<<<nrows, 256, 0, s>>>(out, x, idx, nrows, w);
    return cudaGetLastError();
}

cudaError_t qk_norm_rope(const float* qg, const float* k, const float* v, const uint16_t* qn,
                         const uint16_t* kn, const double* inv, float* Q, float* gate, float* Kc, float* Vc,
                         int t0, int n, cudaStream_t s) {
    qk_norm_rope_kernel<<<n, 32, 0, s>>>(qg, k, v, qn, kn, inv, Q, gate, Kc, Vc, t0, n);
    return cudaGetLastError();
}

cudaError_t attn(const float* Q, const float* Kc, const float* Vc, float* O, int t0, int n, cudaStream_t s) {
    attn_kernel<<<n * kQHeads, 256, 0, s>>>(Q, Kc, Vc, O, t0, n);
    return cudaGetLastError();
}

cudaError_t gate_mul(const float* o, const float* gate, float* u, size_t n, cudaStream_t s) {
    gate_mul_kernel<<<(n + 255) / 256, 256, 0, s>>>(o, gate, u, n);
    return cudaGetLastError();
}

}   // namespace fp4::mc

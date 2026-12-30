#pragma once

#include "common.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Lossless SoA layout for GGML_TYPE_PULI_T1 (same 29 B / 128 weights, VRAM +0 B).
// For a matrix with ne[0] = K (nblk = K / 128), ne[1] = M, N = M * nblk,
// element index is bm = blk * M + row:
//   c0..c5 : 6 * N * uint32_t  (transposed 20-trit chunks, q_map = (b*256+242)/243, MSB-first)
//   tail   :     N * uint16_t  (elements 120..127: {120,122,124,126,0} and {121,123,125,127,0}, q_map)
//   gain   :     N * uint16_t  (2-bit gain indices for the eight 16-weight groups)
//   scale  :     N * uint8_t   (uint8 log scale code s, factor = 2^((s-128)/24))

// Direct-to-file launch log, see fwht.cu: the common logger is asynchronous.
static void puli_debug_log(const char * fmt, ...) {
    if (getenv("GGML_CUDA_PULI_FUSE_DEBUG") == nullptr) {
        return;
    }
    FILE * f = fopen("puli-fusion-debug.log", "a");
    if (f == nullptr) {
        return;
    }
    va_list args;
    va_start(args, fmt);
    vfprintf(f, fmt, args);
    va_end(args);
    fputc('\n', f);
    fclose(f);
}

static inline bool ggml_cuda_puli_t1_can_repack(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_PULI_T1) {
        return false;
    }
    if (t->ne[2] != 1 || t->ne[3] != 1 || (t->ne[0] % QK_PULI_T1) != 0) {
        return false;
    }
    if (!ggml_is_contiguous(t)) {
        return false;
    }
    const size_t nblk = (size_t)t->ne[0] / QK_PULI_T1;
    const size_t n    = (size_t)t->ne[1] * nblk;
    // Keep uint16 gain/tail planes 4-byte aligned (always true for Puli shapes).
    return (n & 1u) == 0 && t->ne[1] > 0 && nblk > 0;
}

static __device__ __forceinline__ int puli_t1_gain_i(const int g) {
    // {31, 43, 56, 74} packed as bytes: branch-free (SASS used to emit BSSY/SEL per call).
    return (int) ((0x4A382B1Fu >> (g << 3)) & 0xFFu);
}

static __device__ __forceinline__ uint32_t puli_t1_qmap(const uint32_t bv) {
    return (bv * 256u + 242u) / 243u;
}

static __device__ __forceinline__ void puli_t1_decode20_swar(const uint32_t w, uint32_t t[5]) {
    uint32_t q_even =  w       & 0x00FF00FFu;
    uint32_t q_odd  = (w >> 8) & 0x00FF00FFu;
#pragma unroll
    for (int l = 0; l < 5; ++l) {
        const uint32_t p0 = q_even * 3u;
        const uint32_t p1 = q_odd  * 3u;
        t[l] = ((p0 >> 8) & 0x00030003u) | (p1 & 0x03000300u);
        if (l < 4) {
            q_even = p0 & 0x00FF00FFu;
            q_odd  = p1 & 0x00FF00FFu;
        }
    }
}

// Same digits as puli_t1_decode20_swar, but the powers of 3 are computed in
// parallel (magic division, exact for b <= 242) instead of a serial x3 chain.
static __device__ __forceinline__ void puli_t1_decode20_magic(const uint32_t w, uint32_t t[5]) {
    constexpr uint32_t M = 0x00FF00FFu;
    const uint32_t e =  w       & M;
    const uint32_t o = (w >> 8) & M;

    // qk = floor(b / 3^k) per 16-bit lane, k = 1..4
    const uint32_t q1e = ((e * 171u) >> 9) & M;
    const uint32_t q1o = ((o * 171u) >> 9) & M;
    const uint32_t q2e = ((e *  57u) >> 9) & M;
    const uint32_t q2o = ((o *  57u) >> 9) & M;
    const uint32_t q3e = ((e *  19u) >> 9) & M;
    const uint32_t q3o = ((o *  19u) >> 9) & M;
    // 3^4 = 81: (b >= 81) + (b >= 162), no lane carry since b + 175 < 65536
    const uint32_t q4e = (((e + 0x00AF00AFu) >> 8) & 0x00010001u) + (((e + 0x005E005Eu) >> 8) & 0x00010001u);
    const uint32_t q4o = (((o + 0x00AF00AFu) >> 8) & 0x00010001u) + (((o + 0x005E005Eu) >> 8) & 0x00010001u);

    t[0] = (e - 3u*q1e) | ((o - 3u*q1o) << 8);
    t[1] = (q1e - 3u*q2e) | ((q1o - 3u*q2o) << 8);
    t[2] = (q2e - 3u*q3e) | ((q2o - 3u*q3o) << 8);
    t[3] = (q3e - 3u*q4e) | ((q3o - 3u*q4o) << 8);
    t[4] = q4e | (q4o << 8);
}

template <bool MAGIC>
static __device__ __forceinline__ void puli_t1_decode20(const uint32_t w, uint32_t t[5]) {
    if constexpr (MAGIC) {
        puli_t1_decode20_magic(w, t);
    } else {
        puli_t1_decode20_swar(w, t);
    }
}

static __device__ __forceinline__ void puli_t1_decode8_tail_swar(const uint32_t tail, uint32_t & t0, uint32_t & t1) {
    uint32_t q0 =  tail       & 0xFFu;
    uint32_t q1 = (tail >> 8) & 0xFFu;
    uint32_t p0, p1;
    p0 = q0 * 3u; p1 = q1 * 3u;
    const uint32_t d0 = p0 >> 8; const uint32_t d1 = p1 >> 8;
    q0 = p0 & 0xFFu; q1 = p1 & 0xFFu;
    p0 = q0 * 3u; p1 = q1 * 3u;
    const uint32_t d2 = p0 >> 8; const uint32_t d3 = p1 >> 8;
    t0 = d0 | (d1 << 8) | (d2 << 16) | (d3 << 24);
    q0 = p0 & 0xFFu; q1 = p1 & 0xFFu;
    p0 = q0 * 3u; p1 = q1 * 3u;
    const uint32_t d4 = p0 >> 8; const uint32_t d5 = p1 >> 8;
    q0 = p0 & 0xFFu; q1 = p1 & 0xFFu;
    p0 = q0 * 3u; p1 = q1 * 3u;
    const uint32_t d6 = p0 >> 8; const uint32_t d7 = p1 >> 8;
    t1 = d4 | (d5 << 8) | (d6 << 16) | (d7 << 24);
}

static __global__ void puli_t1_repack_aos_to_soa_kernel(
        const block_puli_t1 * __restrict__ src, uint8_t * __restrict__ dst,
        const int64_t nrows, const int64_t nblk) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n   = nrows * nblk;
    if (idx >= n) {
        return;
    }
    const int64_t row = idx / nblk;
    const int64_t blk = idx - row * nblk;
    const int64_t bm  = blk * nrows + row;

    const block_puli_t1 * bq = src + idx;

    uint8_t d[128];
#pragma unroll
    for (int bi = 0; bi < 25; ++bi) {
        const uint32_t v  = bq->qs[bi];
        const uint32_t q1 = (v * 171u) >> 9;
        const uint32_t q2 = (v *  57u) >> 9;
        const uint32_t q3 = (v *  19u) >> 9;
        const uint32_t q4 = (v >= 81u) + (v >= 162u);
        d[bi * 5 + 0] = (uint8_t)(v  - 3u * q1);
        d[bi * 5 + 1] = (uint8_t)(q1 - 3u * q2);
        d[bi * 5 + 2] = (uint8_t)(q2 - 3u * q3);
        d[bi * 5 + 3] = (uint8_t)(q3 - 3u * q4);
        d[bi * 5 + 4] = (uint8_t)q4;
    }
    {
        const uint32_t v  = bq->qs[25];
        const uint32_t q1 = (v * 171u) >> 9;
        const uint32_t q2 = (v *  57u) >> 9;
        d[125] = (uint8_t)(v  - 3u * q1);
        d[126] = (uint8_t)(q1 - 3u * q2);
        d[127] = (uint8_t)q2;
    }

    uint32_t * c_base = (uint32_t *)dst;
    uint16_t * tail   = (uint16_t *)(dst + 6 * (size_t)n * 4);
    uint16_t * gain   = (uint16_t *)(dst + 6 * (size_t)n * 4 + (size_t)n * 2);
    uint8_t  * scale  = (uint8_t  *)(dst + 6 * (size_t)n * 4 + (size_t)n * 4);

#pragma unroll
    for (int c = 0; c < 6; ++c) {
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int p = c * 20 + j;
            const uint32_t bv = (uint32_t)d[p] * 81u + (uint32_t)d[p + 4] * 27u +
                                (uint32_t)d[p + 8] * 9u + (uint32_t)d[p + 12] * 3u +
                                (uint32_t)d[p + 16];
            w |= (puli_t1_qmap(bv) << (8 * j));
        }
        c_base[(size_t)c * n + bm] = w;
    }
    {
        const uint32_t b0 = (uint32_t)d[120] * 81u + (uint32_t)d[122] * 27u +
                            (uint32_t)d[124] * 9u  + (uint32_t)d[126] * 3u;
        const uint32_t b1 = (uint32_t)d[121] * 81u + (uint32_t)d[123] * 27u +
                            (uint32_t)d[125] * 9u  + (uint32_t)d[127] * 3u;
        tail[bm] = (uint16_t)(puli_t1_qmap(b0) | (puli_t1_qmap(b1) << 8));
    }
    gain[bm]  = (uint16_t)bq->g[0] | ((uint16_t)bq->g[1] << 8);
    scale[bm] = bq->s;
}

static __global__ void puli_t1_unpack_soa_to_aos_kernel(
        const uint8_t * __restrict__ src, block_puli_t1 * __restrict__ dst,
        const int64_t nrows, const int64_t nblk) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n   = nrows * nblk;
    if (idx >= n) {
        return;
    }
    const int64_t row = idx / nblk;
    const int64_t blk = idx - row * nblk;
    const int64_t bm  = blk * nrows + row;

    const uint32_t * c_base = (const uint32_t *)src;
    const uint16_t * tail   = (const uint16_t *)(src + 6 * (size_t)n * 4);
    const uint16_t * gain   = (const uint16_t *)(src + 6 * (size_t)n * 4 + (size_t)n * 2);
    const uint8_t  * scale  = (const uint8_t  *)(src + 6 * (size_t)n * 4 + (size_t)n * 4);

    uint8_t d[128];
#pragma unroll
    for (int c = 0; c < 6; ++c) {
        uint32_t t[5];
        puli_t1_decode20_swar(c_base[(size_t)c * n + bm], t);
#pragma unroll
        for (int l = 0; l < 5; ++l) {
            const int base = c * 20 + l * 4;
            d[base + 0] = (uint8_t)( t[l]        & 0xFFu);
            d[base + 1] = (uint8_t)((t[l] >>  8) & 0xFFu);
            d[base + 2] = (uint8_t)((t[l] >> 16) & 0xFFu);
            d[base + 3] = (uint8_t)((t[l] >> 24) & 0xFFu);
        }
    }
    {
        uint32_t t0, t1;
        puli_t1_decode8_tail_swar(tail[bm], t0, t1);
        d[120] = (uint8_t)( t0        & 0xFFu); d[121] = (uint8_t)((t0 >>  8) & 0xFFu);
        d[122] = (uint8_t)((t0 >> 16) & 0xFFu); d[123] = (uint8_t)((t0 >> 24) & 0xFFu);
        d[124] = (uint8_t)( t1        & 0xFFu); d[125] = (uint8_t)((t1 >>  8) & 0xFFu);
        d[126] = (uint8_t)((t1 >> 16) & 0xFFu); d[127] = (uint8_t)((t1 >> 24) & 0xFFu);
    }

    block_puli_t1 * bq = dst + idx;
#pragma unroll
    for (int bi = 0; bi < 25; ++bi) {
        bq->qs[bi] = (uint8_t)(d[bi * 5] + 3 * d[bi * 5 + 1] + 9 * d[bi * 5 + 2] + 27 * d[bi * 5 + 3] + 81 * d[bi * 5 + 4]);
    }
    bq->qs[25] = (uint8_t)(d[125] + 3 * d[126] + 9 * d[127]);
    const uint16_t g16 = gain[bm];
    bq->g[0] = (uint8_t)(g16 & 0xFFu);
    bq->g[1] = (uint8_t)(g16 >> 8);
    bq->s    = scale[bm];
}

static inline void ggml_cuda_puli_t1_repack_upload(
        uint8_t * dst_gpu, const void * src_host, const size_t size,
        const int64_t nrows, const int64_t nblk, cudaStream_t stream) {
    void * d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, size));
    CUDA_CHECK(cudaMemcpyAsync(d_tmp, src_host, size, cudaMemcpyHostToDevice, stream));
    const int64_t n = nrows * nblk;
    const int64_t blocks = (n + 255) / 256;
    puli_t1_repack_aos_to_soa_kernel<<<(uint32_t)blocks, 256, 0, stream>>>(
        (const block_puli_t1 *)d_tmp, dst_gpu, nrows, nblk);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_tmp));
}

static inline void ggml_cuda_puli_t1_unpack_download(
        void * dst_host, const uint8_t * src_gpu, const size_t size,
        const int64_t nrows, const int64_t nblk, cudaStream_t stream) {
    void * d_tmp = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tmp, size));
    const int64_t n = nrows * nblk;
    const int64_t blocks = (n + 255) / 256;
    puli_t1_unpack_soa_to_aos_kernel<<<(uint32_t)blocks, 256, 0, stream>>>(
        src_gpu, (block_puli_t1 *)d_tmp, nrows, nblk);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(dst_host, d_tmp, size, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_tmp));
}

template <bool MAGIC>
static __device__ __forceinline__ float puli_t1_dot_block_swar(
        const uint32_t c0, const uint32_t c1, const uint32_t c2,
        const uint32_t c3, const uint32_t c4, const uint32_t c5,
        const uint32_t tail, const uint32_t g16, const uint32_t sc,
        const uint32_t * __restrict__ sx4, const int16_t * __restrict__ ssum16,
        const float * __restrict__ sd8, const float * __restrict__ sexp) {
    uint32_t t[5];
    int a0, a1, a2, a3, a4, a5, a6, a7;
    float acc = 0.0f;
    const float bscale = sexp[sc];

    puli_t1_decode20<MAGIC>(c0, t);
    a0 = ggml_cuda_dp4a((int)t[0], (int)sx4[ 0], 0);
    a0 = ggml_cuda_dp4a((int)t[1], (int)sx4[ 1], a0);
    a0 = ggml_cuda_dp4a((int)t[2], (int)sx4[ 2], a0);
    a0 = ggml_cuda_dp4a((int)t[3], (int)sx4[ 3], a0);
    a1 = ggml_cuda_dp4a((int)t[4], (int)sx4[ 4], 0);

    puli_t1_decode20<MAGIC>(c1, t);
    a1 = ggml_cuda_dp4a((int)t[0], (int)sx4[ 5], a1);
    a1 = ggml_cuda_dp4a((int)t[1], (int)sx4[ 6], a1);
    a1 = ggml_cuda_dp4a((int)t[2], (int)sx4[ 7], a1);
    acc = fmaf((float)(puli_t1_gain_i( g16        & 3) * (a0 - ssum16[0]) +
                       puli_t1_gain_i((g16 >>  2) & 3) * (a1 - ssum16[1])), bscale * sd8[0], acc);
    a2 = ggml_cuda_dp4a((int)t[3], (int)sx4[ 8], 0);
    a2 = ggml_cuda_dp4a((int)t[4], (int)sx4[ 9], a2);

    puli_t1_decode20<MAGIC>(c2, t);
    a2 = ggml_cuda_dp4a((int)t[0], (int)sx4[10], a2);
    a2 = ggml_cuda_dp4a((int)t[1], (int)sx4[11], a2);
    a3 = ggml_cuda_dp4a((int)t[2], (int)sx4[12], 0);
    a3 = ggml_cuda_dp4a((int)t[3], (int)sx4[13], a3);
    a3 = ggml_cuda_dp4a((int)t[4], (int)sx4[14], a3);

    puli_t1_decode20<MAGIC>(c3, t);
    a3 = ggml_cuda_dp4a((int)t[0], (int)sx4[15], a3);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  4) & 3) * (a2 - ssum16[2]) +
                       puli_t1_gain_i((g16 >>  6) & 3) * (a3 - ssum16[3])), bscale * sd8[1], acc);
    a4 = ggml_cuda_dp4a((int)t[1], (int)sx4[16], 0);
    a4 = ggml_cuda_dp4a((int)t[2], (int)sx4[17], a4);
    a4 = ggml_cuda_dp4a((int)t[3], (int)sx4[18], a4);
    a4 = ggml_cuda_dp4a((int)t[4], (int)sx4[19], a4);

    puli_t1_decode20<MAGIC>(c4, t);
    a5 = ggml_cuda_dp4a((int)t[0], (int)sx4[20], 0);
    a5 = ggml_cuda_dp4a((int)t[1], (int)sx4[21], a5);
    a5 = ggml_cuda_dp4a((int)t[2], (int)sx4[22], a5);
    a5 = ggml_cuda_dp4a((int)t[3], (int)sx4[23], a5);
    acc = fmaf((float)(puli_t1_gain_i((g16 >>  8) & 3) * (a4 - ssum16[4]) +
                       puli_t1_gain_i((g16 >> 10) & 3) * (a5 - ssum16[5])), bscale * sd8[2], acc);
    a6 = ggml_cuda_dp4a((int)t[4], (int)sx4[24], 0);

    puli_t1_decode20<MAGIC>(c5, t);
    a6 = ggml_cuda_dp4a((int)t[0], (int)sx4[25], a6);
    a6 = ggml_cuda_dp4a((int)t[1], (int)sx4[26], a6);
    a6 = ggml_cuda_dp4a((int)t[2], (int)sx4[27], a6);
    a7 = ggml_cuda_dp4a((int)t[3], (int)sx4[28], 0);
    a7 = ggml_cuda_dp4a((int)t[4], (int)sx4[29], a7);

    uint32_t tt0, tt1;
    puli_t1_decode8_tail_swar(tail, tt0, tt1);
    a7 = ggml_cuda_dp4a((int)tt0, (int)sx4[30], a7);
    a7 = ggml_cuda_dp4a((int)tt1, (int)sx4[31], a7);
    acc = fmaf((float)(puli_t1_gain_i((g16 >> 12) & 3) * (a6 - ssum16[6]) +
                       puli_t1_gain_i((g16 >> 14) & 3) * (a7 - ssum16[7])), bscale * sd8[3], acc);
    return acc;
}

template <int THREADS, bool USE_ATOMIC, int TILE_BLK, bool MAGIC = false>
static __global__ void puli_t1_soa_gemv_kernel(
        const uint8_t * __restrict__ base, const block_q8_1 * __restrict__ vy,
        float * __restrict__ dst, const half * __restrict__ row_ref,
        const int nrows, const int nblk, const int chunk_blk) {
    const size_t n = (size_t)nrows * nblk;
    const uint32_t * c0    = (const uint32_t *)(base + 0 * n * 4);
    const uint32_t * c1    = (const uint32_t *)(base + 1 * n * 4);
    const uint32_t * c2    = (const uint32_t *)(base + 2 * n * 4);
    const uint32_t * c3    = (const uint32_t *)(base + 3 * n * 4);
    const uint32_t * c4    = (const uint32_t *)(base + 4 * n * 4);
    const uint32_t * c5    = (const uint32_t *)(base + 5 * n * 4);
    const uint16_t * tail  = (const uint16_t *)(base + 6 * n * 4);
    const uint16_t * gain  = (const uint16_t *)(base + 6 * n * 4 + n * 2);
    const uint8_t  * scale = (const uint8_t  *)(base + 6 * n * 4 + n * 4);

    __shared__ uint32_t sx4[TILE_BLK * 32];
    __shared__ int16_t  ssum16[TILE_BLK * 8];
    __shared__ float    sd8[TILE_BLK * 4];
    __shared__ float    sexp[256];

    const int tid = threadIdx.x;
    for (int i = tid; i < 256; i += THREADS) {
        sexp[i] = 0.02f * exp2f(((float)i - 128.0f) / 24.0f);
    }

    const int row = blockIdx.x * THREADS + tid;
    const int b_slice_start = blockIdx.y * chunk_blk;
    const int b_slice_end   = min(b_slice_start + chunk_blk, nblk);

    float acc = 0.0f;
    for (int t0 = b_slice_start; t0 < b_slice_end; t0 += TILE_BLK) {
        const int t_cnt = min(TILE_BLK, b_slice_end - t0);
        for (int i = tid; i < t_cnt * 4; i += THREADS) {
            const int qidx = t0 * 4 + i;
            sd8[i] = __low2float(vy[qidx].ds);
            const uint32_t * q = (const uint32_t *)vy[qidx].qs;
            int s0 = 0, s1 = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t v = q[j];
                sx4[i * 8 + j] = v;
                s0 += (int8_t)(v & 0xFF) + (int8_t)((v >> 8) & 0xFF) + (int8_t)((v >> 16) & 0xFF) + (int8_t)((v >> 24) & 0xFF);
            }
#pragma unroll
            for (int j = 4; j < 8; ++j) {
                const uint32_t v = q[j];
                sx4[i * 8 + j] = v;
                s1 += (int8_t)(v & 0xFF) + (int8_t)((v >> 8) & 0xFF) + (int8_t)((v >> 16) & 0xFF) + (int8_t)((v >> 24) & 0xFF);
            }
            ssum16[i * 2 + 0] = (int16_t)s0;
            ssum16[i * 2 + 1] = (int16_t)s1;
        }
        __syncthreads();

        if (row < nrows) {
            for (int bl = 0; bl < t_cnt; ++bl) {
                const size_t idx = (size_t)(t0 + bl) * nrows + row;
                acc += puli_t1_dot_block_swar<MAGIC>(
                    c0[idx], c1[idx], c2[idx], c3[idx], c4[idx], c5[idx],
                    tail[idx], gain[idx], scale[idx],
                    sx4 + bl * 32, ssum16 + bl * 8, sd8 + bl * 4, sexp);
            }
        }
        if (t0 + TILE_BLK < b_slice_end) {
            __syncthreads();
        }
    }

    if (row < nrows) {
        // ref is linear, so scaling each split partial gives the same sum.
        const float rs = row_ref ? __half2float(row_ref[row]) : 1.0f;
        if constexpr (USE_ATOMIC) {
            atomicAdd(&dst[row], acc * rs);
        } else {
            dst[row] = acc * rs;
        }
    }
}

static __device__ __forceinline__ void puli_t1_pack_q8_block_smem(
        uint16_t * s16, const half hd, const uint32_t t[8], const int g0_i, const int g1_i) {
    s16[0] = __half_as_ushort(hd);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int g_i = (j < 4) ? g0_i : g1_i;
        const uint32_t v = t[j];
        const uint8_t b0 = (uint8_t)(int8_t)(((int)( v        & 0xFFu) - 1) * g_i);
        const uint8_t b1 = (uint8_t)(int8_t)(((int)((v >>  8) & 0xFFu) - 1) * g_i);
        const uint8_t b2 = (uint8_t)(int8_t)(((int)((v >> 16) & 0xFFu) - 1) * g_i);
        const uint8_t b3 = (uint8_t)(int8_t)(((int)((v >> 24) & 0xFFu) - 1) * g_i);
        s16[1 + j * 2 + 0] = (uint16_t)((uint32_t)b0 | ((uint32_t)b1 << 8));
        s16[1 + j * 2 + 1] = (uint16_t)((uint32_t)b2 | ((uint32_t)b3 << 8));
    }
}

// Lossless expansion from SoA PULI_T1 to standard Q8_0 (0.02 * {31,43,56,74} exact in int8_t).
// Coalesced reads (lane=row) -> shared memory transpose (32 rows x 4 blks) -> coalesced uint32 writes.
static __global__ void puli_t1_soa_to_q8_0_kernel(
        const uint8_t * __restrict__ base, block_q8_0 * __restrict__ dst,
        const int64_t nrows, const int64_t nblk, const int64_t row_start, const int64_t tile_rows) {
    __shared__ uint32_t smem[32][137];
    __shared__ float    sexp[256];

    const int tid  = threadIdx.x; // 0..127
    const int warp = tid >> 5;    // 0..3 -> blk_off
    const int lane = tid & 31;    // 0..31 -> row_off

    for (int i = tid; i < 256; i += 128) {
        sexp[i] = 0.02f * exp2f(((float)i - 128.0f) / 24.0f);
    }
    __syncthreads();

    const int64_t lr0  = (int64_t)blockIdx.x * 32;
    const int64_t row0 = row_start + lr0;
    const int64_t blk0 = (int64_t)blockIdx.y * 4;
    const int64_t row  = row0 + lane;
    const int64_t blk  = blk0 + warp;
    const int r_cnt = (int)min((int64_t)32, tile_rows - lr0);
    const int b_cnt = (int)min((int64_t)4,  nblk      - blk0);

    if (lr0 + lane < tile_rows && row < nrows && blk < nblk) {
        const size_t n  = (size_t)nrows * nblk;
        const size_t bm = (size_t)blk * nrows + row;
        const uint32_t * c0    = (const uint32_t *)(base + 0 * n * 4);
        const uint32_t * c1    = (const uint32_t *)(base + 1 * n * 4);
        const uint32_t * c2    = (const uint32_t *)(base + 2 * n * 4);
        const uint32_t * c3    = (const uint32_t *)(base + 3 * n * 4);
        const uint32_t * c4    = (const uint32_t *)(base + 4 * n * 4);
        const uint32_t * c5    = (const uint32_t *)(base + 5 * n * 4);
        const uint16_t * tail  = (const uint16_t *)(base + 6 * n * 4);
        const uint16_t * gain  = (const uint16_t *)(base + 6 * n * 4 + n * 2);
        const uint8_t  * scale = (const uint8_t  *)(base + 6 * n * 4 + n * 4);

        uint32_t tc0[5], tc1[5], tc2[5], tc3[5], tc4[5], tc5[5], tt0, tt1;
        puli_t1_decode20_swar(c0[bm], tc0);
        puli_t1_decode20_swar(c1[bm], tc1);
        puli_t1_decode20_swar(c2[bm], tc2);
        puli_t1_decode20_swar(c3[bm], tc3);
        puli_t1_decode20_swar(c4[bm], tc4);
        puli_t1_decode20_swar(c5[bm], tc5);
        puli_t1_decode8_tail_swar(tail[bm], tt0, tt1);

        const uint32_t g16 = gain[bm];
        const half hd = __float2half_rn(sexp[scale[bm]]);
        uint16_t * s16 = (uint16_t *)&smem[lane][warp * 34];

        const uint32_t q0[8] = { tc0[0], tc0[1], tc0[2], tc0[3], tc0[4], tc1[0], tc1[1], tc1[2] };
        const uint32_t q1[8] = { tc1[3], tc1[4], tc2[0], tc2[1], tc2[2], tc2[3], tc2[4], tc3[0] };
        const uint32_t q2[8] = { tc3[1], tc3[2], tc3[3], tc3[4], tc4[0], tc4[1], tc4[2], tc4[3] };
        const uint32_t q3[8] = { tc4[4], tc5[0], tc5[1], tc5[2], tc5[3], tc5[4], tt0,    tt1    };

        puli_t1_pack_q8_block_smem(s16 +  0, hd, q0, puli_t1_gain_i( g16        & 3), puli_t1_gain_i((g16 >>  2) & 3));
        puli_t1_pack_q8_block_smem(s16 + 17, hd, q1, puli_t1_gain_i((g16 >>  4) & 3), puli_t1_gain_i((g16 >>  6) & 3));
        puli_t1_pack_q8_block_smem(s16 + 34, hd, q2, puli_t1_gain_i((g16 >>  8) & 3), puli_t1_gain_i((g16 >> 10) & 3));
        puli_t1_pack_q8_block_smem(s16 + 51, hd, q3, puli_t1_gain_i((g16 >> 12) & 3), puli_t1_gain_i((g16 >> 14) & 3));
    }
    __syncthreads();

    const int n_u32 = b_cnt * 34;
    for (int r = 0; r < r_cnt; ++r) {
        uint32_t * g_out = (uint32_t *)(dst + ((size_t)(lr0 + r) * nblk + blk0) * 4);
        if (tid < n_u32) {
            g_out[tid] = smem[r][tid];
        }
        if (tid + 128 < n_u32) {
            g_out[tid + 128] = smem[r][tid + 128];
        }
    }
}

static inline int puli_env_int(const char * name, const int def) {
    const char * v = getenv(name);
    return v != nullptr ? atoi(v) : def;
}

template <int THREADS, bool ATOMIC, int TILE, bool MAGIC>
static inline void puli_t1_launch_one(const uint8_t * base, const block_q8_1 * vy, float * dst, const half * ref,
        const int M, const int nb, const int sk, cudaStream_t stream) {
    const int cb = (nb + sk - 1) / sk;
    if constexpr (ATOMIC) {
        CUDA_CHECK(cudaMemsetAsync(dst, 0, (size_t) M * sizeof(float), stream));
    }
    puli_t1_soa_gemv_kernel<THREADS, ATOMIC, TILE, MAGIC><<<dim3((M + THREADS - 1) / THREADS, sk), THREADS, 0, stream>>>(
            base, vy, dst, ref, M, nb, cb);
    CUDA_CHECK(cudaGetLastError());
}

// Sweep knobs: GGML_PULI_SK (1,2,4), GGML_PULI_THREADS (128,256),
// GGML_PULI_TILE (16,40,52), GGML_PULI_MAGIC (0,1). Read once per process.
static inline void puli_t1_launch(const uint8_t * base, const block_q8_1 * vy, float * dst, const half * ref,
        const int M, const int nb, int sk, int threads, int tile, bool magic, cudaStream_t stream) {
    static const int env_sk      = puli_env_int("GGML_PULI_SK", -1);
    static const int env_threads = puli_env_int("GGML_PULI_THREADS", -1);
    static const int env_tile    = puli_env_int("GGML_PULI_TILE", -1);
    static const int env_magic   = puli_env_int("GGML_PULI_MAGIC", -1);
    if (env_sk      > 0) sk      = env_sk;
    if (env_threads > 0) threads = env_threads;
    if (env_tile    > 0) tile    = env_tile;
    if (env_magic   >= 0) magic  = env_magic != 0;

    const bool atomic = sk > 1;
    const int  key    = (threads == 256 ? 100000 : 0) + (atomic ? 10000 : 0) + tile * 100 + (magic ? 1 : 0);

    puli_debug_log("gemv M=%d nblk=%d sk=%d threads=%d tile=%d magic=%d grid=(%d,%d) ref=%p dst=%p",
            M, nb, sk, threads, tile, (int) magic, (M + threads - 1) / threads, sk, ref, dst);

    switch (key) {
        case   1600: puli_t1_launch_one<128, false, 16, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case  11600: puli_t1_launch_one<128, true,  16, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case   1601: puli_t1_launch_one<128, false, 16, true >(base, vy, dst, ref, M, nb, sk, stream); break;
        case  11601: puli_t1_launch_one<128, true,  16, true >(base, vy, dst, ref, M, nb, sk, stream); break;
        case   4000: puli_t1_launch_one<128, false, 40, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case  14000: puli_t1_launch_one<128, true,  40, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case   5200: puli_t1_launch_one<128, false, 52, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case  15200: puli_t1_launch_one<128, true,  52, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case  3200:  puli_t1_launch_one<128, false, 32, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case 101600: puli_t1_launch_one<256, false, 16, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case 111600: puli_t1_launch_one<256, true,  16, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case 105200: puli_t1_launch_one<256, false, 52, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case 115200: puli_t1_launch_one<256, true,  52, false>(base, vy, dst, ref, M, nb, sk, stream); break;
        case 105201: puli_t1_launch_one<256, false, 52, true >(base, vy, dst, ref, M, nb, sk, stream); break;
        case 115201: puli_t1_launch_one<256, true,  52, true >(base, vy, dst, ref, M, nb, sk, stream); break;
        default:
            GGML_ABORT("%s: no PULI_T1 GEMV instantiation for threads=%d sk=%d tile=%d magic=%d\n",
                    __func__, threads, sk, tile, (int) magic);
    }
}

static inline void ggml_cuda_mul_mat_puli_t1_soa(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * row_ref = nullptr) {
    const int64_t ne00 = src0->ne[0]; // K
    const int64_t ne01 = src0->ne[1]; // M
    const int64_t ne10 = src1->ne[0]; // K
    const int64_t ne11 = src1->ne[1]; // batch / n_tokens
    const int64_t nblk = ne00 / QK_PULI_T1;
    cudaStream_t stream = ctx.stream();
    const half * ref_d = row_ref ? (const half *) row_ref->data : nullptr;

    // ref is only folded into the single-token GEMV epilogue, never into the
    // prefill Q8_0 MMQ path (that path keeps the separate mul).
    GGML_ASSERT(row_ref == nullptr || ne11 == 1);

    if (ne11 == 1) {
        const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), (size_t)ne10_padded * sizeof(block_q8_1) / QK8_1);
        const int64_t s11 = src1->nb[1] / sizeof(float);
        const int64_t s12 = src1->nb[2] / sizeof(float);
        const int64_t s13 = src1->nb[3] / sizeof(float);
        puli_debug_log("q8_1 x=%p vy=%p ne10=%d padded=%d s=(%d,%d,%d) grid=(%d,1,1)",
                src1->data, src1_q8_1.get(), (int) ne10, (int) ne10_padded,
                (int) s11, (int) s12, (int) s13, (int) ((ne10_padded + 255) / 256));
        // This reads src1 into the Q8_1 scratch. It must stay before the dst
        // zeroing (split-K atomics) and the GEMV below, so dst may alias src1.
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(),
                               ne10, s11, s12, s13, ne10_padded, 1, 1, 1, stream);

        const uint8_t * base = (const uint8_t *)src0->data;
        const block_q8_1 * vy = (const block_q8_1 *)src1_q8_1.get();
        float * dst_d = (float *)dst->data;
        const int M = (int)ne01;
        const int nb = (int)nblk;

        int threads = 128;
        int tile    = 16;
        int sk      = 4;
        bool magic  = false;
        if (ne00 == 6656 && M >= 16384) {
            threads = 256; tile = 52; sk = 1;
        } else if (ne00 == 19968 && M >= 4096) {
            threads = 128; tile = 40; sk = 4;
        } else if (ne00 == 6656 || ne00 == 4096) {
            threads = 128; tile = 16; sk = 4;
        } else {
            threads = 128; tile = 32; sk = 1;
        }
        puli_t1_launch(base, vy, dst_d, ref_d, M, nb, sk, threads, tile, magic, stream);
        return;
    }

    // Prefill / batch >= 2: lossless L2-tiled expansion to Q8_0 scratch + existing Q8_0 MMQ.
    // Keep scratch <= ~24 MiB so expanded Q8_0 stays resident in L2 between expand and MMQ.
    const size_t row_bytes_q8_0 = ((size_t)ne00 / QK8_0) * sizeof(block_q8_0);
    int64_t tile_rows = (int64_t)((24ULL * 1024 * 1024) / row_bytes_q8_0);
    tile_rows = (tile_rows / 128) * 128;
    if (tile_rows < 512) {
        tile_rows = 512;
    }
    if (tile_rows > ne01) {
        tile_rows = ne01;
    }

    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    ggml_cuda_quantize_mmq_q8_1_for_q8_0(ctx, src1, src1_q8_1, tile_rows);

    ggml_cuda_pool_alloc<char> src0_q8_0(ctx.pool(), (size_t)tile_rows * row_bytes_q8_0);
    for (int64_t r0 = 0; r0 < ne01; r0 += tile_rows) {
        const int64_t tr = min(tile_rows, ne01 - r0);
        puli_t1_soa_to_q8_0_kernel<<<dim3((uint32_t)((tr + 31) / 32), (uint32_t)((nblk + 3) / 4)), 128, 0, stream>>>(
            (const uint8_t *)src0->data, (block_q8_0 *)src0_q8_0.get(), ne01, nblk, r0, tr);
        CUDA_CHECK(cudaGetLastError());
        ggml_cuda_mul_mat_q_q8_0_raw(ctx, src0_q8_0.get(), ne00, tr, src1_q8_1.get(), src1, dst, r0);
    }
}

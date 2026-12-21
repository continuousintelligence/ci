// CI-Proto rank-4 Mamba-3 CPU inference. FP32 state with BF16 contractions.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <new>
#include <omp.h>

namespace {
constexpr int N = 128, P = 64, R = 4;
using Vec = __m512;

// Each worker needs 64 KiB of state, which can exceed an OpenMP thread stack.
struct alignas(64) Workspace {
    Vec state[P / 16][N], last[P / 16][N];
};

inline Vec bf(Vec x) {
    return _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(x));
}
inline Vec splat(float x) { return _mm512_set1_ps(x); }
inline Vec load(const float* x) { return _mm512_loadu_ps(x); }

// Rotate the first 32 pairs of each vector. The two halves are 64 apart.
// Keep only one head and time step of expanded data in the thread's cache.
inline void rotate(float (&dst)[R][N], const float* src, const float* bias,
                   const float* co, const float* si) {
    for (int r = 0; r < R; ++r) {
        for (int n = 0; n < N / 2; n += 16) {
            const int j = N * r + n;
            Vec a = load(src + j) + load(bias + j);
            Vec b = load(src + j + 64) + load(bias + j + 64);
            Vec first = a, second = b;
            if (n < 32) {
                Vec c = load(co + n), s = load(si + n);
                first = a * c - b * s;
                second = a * s + b * c;
            }
            _mm512_store_ps(dst[r] + n, bf(first));
            _mm512_store_ps(dst[r] + n + 64, bf(second));
        }
    }
}
} // namespace

extern "C" bool ci_mamba3_scan(int batch, int length, int heads, int threads,
                     const float* kn, const float* qn, const float* kb, const float* qb,
                     const float* co, const float* si, const float* x, const float* wx,
                     const float* alpha, const float* beta, const float* gamma,
                     const float* skip, const float* gates, const float* wo,
                     uint16_t* out) {
    const int workers = std::min(threads, batch * heads);
    std::unique_ptr<Workspace[]> work(new (std::nothrow) Workspace[workers]);
    if (!work) return false;
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (int u = 0; u < batch * heads; ++u) {
        const int b = u / heads, h = u % heads;
        auto& workspace = work[omp_get_thread_num()];
        std::memset(&workspace, 0, sizeof(workspace));
        auto& state = workspace.state;
        auto& last = workspace.last;
        alignas(64) float k[R][N], q[R][N];
        for (int t = 0; t < length; ++t) {
            const int row = b * length + t, i = row * heads + h;
            rotate(k, kn + row * R * N, kb + h * R * N, co + i * 32, si + i * 32);
            rotate(q, qn + row * R * N, qb + h * R * N, co + i * 32, si + i * 32);
            const Vec a = splat(alpha[i]), d = splat(beta[i]), g = splat(gamma[i]);
            for (int tile = 0; tile < P / 16; ++tile) {
                const int p = 16 * tile;
                const Vec xv = load(x + i * P + p);
                Vec v[R], raw[R], y[R] = {};
                for (int r = 0; r < R; ++r) {
                    raw[r] = xv * load(wx + (h * R + r) * P + p);
                    v[r] = bf(raw[r]);
                }
                // Use independent even and odd accumulators for the BF16 dot products.
                // FMAs below have BF16 factors. Keep the FP32 state multiply
                // and add operations separate (compile with -ffp-contract=off).
                for (int block = 0; block < N; block += 32) {
                    Vec acc[2][R] = {};
                    auto update = [&](int n, Vec (&dest)[R]) {
                        const Vec even = _mm512_fmadd_ps(splat(k[2][n]), v[2], splat(k[0][n]) * v[0]);
                        const Vec odd = _mm512_fmadd_ps(splat(k[3][n]), v[3], splat(k[1][n]) * v[1]);
                        const Vec curr = bf(even + odd);
                        const Vec next = (a * state[tile][n] + d * last[tile][n]) + g * curr;
                        last[tile][n] = curr;
                        state[tile][n] = next;
                        const Vec s = bf(next);
                        for (int r = 0; r < R; ++r)
                            dest[r] = _mm512_fmadd_ps(s, splat(q[r][n]), dest[r]);
                    };
                    for (int n = block; n < block + 32; n += 2) {
                        update(n, acc[0]);
                        update(n + 1, acc[1]);
                    }
                    for (int r = 0; r < R; ++r)
                        y[r] += acc[0][r] + acc[1][r];
                }
                Vec part[R];
                for (int r = 0; r < R; ++r) {
                    Vec step = (bf(y[r]) + splat(skip[h]) * raw[r]) * load(gates + (i * R + r) * P + p);
                    part[r] = bf(step) * bf(load(wo + (h * R + r) * P + p));
                }
                const Vec result = (part[0] + part[2]) + (part[1] + part[3]);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i * P + p),
                                    (__m256i)_mm512_cvtneps_pbh(result));
            }
        }
    }
    return true;
}

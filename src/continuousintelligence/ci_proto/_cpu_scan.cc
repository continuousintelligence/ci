// CI-Proto rank-4 Mamba-3 CPU inference. FP32 state with BF16 contractions.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#if defined(__AVX512BF16__)
#include <immintrin.h>
#endif
#if defined(_WIN32)
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <atomic>
#elif defined(__APPLE__)
#include <dispatch/dispatch.h>
#else
#include <omp.h>
#endif

namespace {
constexpr int N = 128, P = 64, R = 4;
#if defined(__AVX512BF16__)
using Vec = __m512;
inline Vec bf(Vec x) {
    return _mm512_cvtpbh_ps(_mm512_cvtneps_pbh(x));
}
inline Vec splat(float x) { return _mm512_set1_ps(x); }
inline Vec load(const float* x) { return _mm512_loadu_ps(x); }
inline Vec madd(Vec a, Vec b, Vec c) { return _mm512_fmadd_ps(a, b, c); }
inline void store_bf(uint16_t* out, Vec x) {
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out), (__m256i)_mm512_cvtneps_pbh(x));
}
#else
// Clang lowers these vectors to AVX2 on capable PCs and NEON on Apple silicon.
#ifdef __AVX2__
constexpr int bytes = 32;
#else
constexpr int bytes = 16;
#endif
using Vec = float __attribute__((vector_size(bytes)));
using Bits = uint32_t __attribute__((vector_size(bytes)));
using Half = uint16_t __attribute__((vector_size(bytes / 2)));
inline Bits rounded(Vec x) {
    // Round to nearest BF16, ties to even. Preserve infinities and quiet NaNs.
    Bits u;
    std::memcpy(&u, &x, sizeof(u));
    const Bits rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return ((u & 0x7fffffffu) > 0x7f800000u) ? (u | 0x00400000u) : rounded;
}
inline Vec bf(Vec x) {
    const Bits u = rounded(x) & 0xffff0000u;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}
inline Vec splat(float x) { return Vec{} + x; }
inline Vec load(const float* x) {
    Vec v;
    std::memcpy(&v, x, sizeof(v));
    return v;
}
inline Vec madd(Vec a, Vec b, Vec c) {
    // Two BF16 factors have an exactly representable FP32 product.
    return a * b + c;
}
inline void store_bf(uint16_t* out, Vec x) {
    const Half packed = __builtin_convertvector(rounded(x) >> 16, Half);
    std::memcpy(out, &packed, sizeof(packed));
}
#endif
constexpr int width = sizeof(Vec) / sizeof(float);

// Each worker needs 64 KiB of state, which can exceed a thread stack.
struct alignas(64) Workspace {
    Vec state[P / width][N], last[P / width][N];
};

inline void store(float* out, Vec x) { std::memcpy(out, &x, sizeof(x)); }

// Rotate the first 32 pairs of each vector. The two halves are 64 apart.
// Keep only one head and time step of expanded data in the thread's cache.
inline void rotate(float (&dst)[R][N], const float* src, const float* bias,
                   const float* co, const float* si) {
    for (int r = 0; r < R; ++r) {
        for (int n = 0; n < N / 2; n += width) {
            const int j = N * r + n;
            Vec a = load(src + j) + load(bias + j);
            Vec b = load(src + j + 64) + load(bias + j + 64);
            Vec first = a, second = b;
            if (n < 32) {
                Vec c = load(co + n), s = load(si + n);
                first = a * c - b * s;
                second = a * s + b * c;
            }
            store(dst[r] + n, bf(first));
            store(dst[r] + n + 64, bf(second));
        }
    }
}
} // namespace

extern "C"
#ifdef _WIN32
__declspec(dllexport)
#endif
bool ci_mamba3_scan(int batch, int length, int heads, int threads,
                     const float* kn, const float* qn, const float* kb, const float* qb,
                     const float* co, const float* si, const float* x, const float* wx,
                     const float* alpha, const float* beta, const float* gamma,
                     const float* skip, const float* gates, const float* wo,
                     uint16_t* out) {
    const int workers = std::min(threads, batch * heads);
    std::unique_ptr<Workspace[]> work(new (std::nothrow) Workspace[workers]);
    if (!work) return false;
    auto scan = [&](int u, Workspace& workspace) {
        const int b = u / heads, h = u % heads;
        std::memset(&workspace, 0, sizeof(workspace));
        auto& state = workspace.state;
        auto& last = workspace.last;
        alignas(64) float k[R][N], q[R][N];
        for (int t = 0; t < length; ++t) {
            const int row = b * length + t, i = row * heads + h;
            rotate(k, kn + row * R * N, kb + h * R * N, co + i * 32, si + i * 32);
            rotate(q, qn + row * R * N, qb + h * R * N, co + i * 32, si + i * 32);
            const Vec a = splat(alpha[i]), d = splat(beta[i]), g = splat(gamma[i]);
            for (int tile = 0; tile < P / width; ++tile) {
                const int p = width * tile;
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
                        const Vec even = madd(splat(k[2][n]), v[2], splat(k[0][n]) * v[0]);
                        const Vec odd = madd(splat(k[3][n]), v[3], splat(k[1][n]) * v[1]);
                        const Vec curr = bf(even + odd);
                        const Vec next = (a * state[tile][n] + d * last[tile][n]) + g * curr;
                        last[tile][n] = curr;
                        state[tile][n] = next;
                        const Vec s = bf(next);
                        for (int r = 0; r < R; ++r)
                            dest[r] = madd(s, splat(q[r][n]), dest[r]);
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
                store_bf(out + i * P + p, result);
            }
        }
    };
#if defined(_WIN32) || defined(__APPLE__)
    // Reuse system workers. Each scan owns its workspaces until all jobs finish.
    auto run = [&](int worker) {
        for (int u = worker; u < batch * heads; u += workers)
            scan(u, work[worker]);
    };
    if (workers == 1) {
        run(0);
        return true;
    }
#ifdef _WIN32
    struct Job {
        decltype(run)& execute;
        std::atomic<int> next{1};
    } job{run};
    auto callback = [](PTP_CALLBACK_INSTANCE, void* context, PTP_WORK) {
        auto& job = *static_cast<Job*>(context);
        job.execute(job.next.fetch_add(1, std::memory_order_relaxed));
    };
    PTP_WORK task = CreateThreadpoolWork(callback, &job, nullptr);
    if (!task) return false;
    for (int i = 1; i < workers; ++i) SubmitThreadpoolWork(task);
    run(0);
    WaitForThreadpoolWorkCallbacks(task, FALSE);
    CloseThreadpoolWork(task);
#else
    dispatch_apply_f(workers, DISPATCH_APPLY_AUTO, &run, [](void* context, size_t i) {
        (*static_cast<decltype(run)*>(context))(static_cast<int>(i));
    });
#endif
#else
    #pragma omp parallel for schedule(static) num_threads(workers)
    for (int u = 0; u < batch * heads; ++u)
        scan(u, work[omp_get_thread_num()]);
#endif
    return true;
}

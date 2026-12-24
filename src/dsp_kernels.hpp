#pragma once
#include <algorithm>
#include <complex>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define SIG_EXTRACT_AVX2 1
#endif

namespace sig_extract::kernels {
using IQ = std::complex<float>;

inline bool has_avx2() {
#ifdef SIG_EXTRACT_AVX2
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

// Only independent output ranges run concurrently. The caller owns all
// oscillator, filter history and resampler state between batches.
class Workers {
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::vector<std::thread> threads_;
    std::function<void(size_t)> job_;
    size_t generation_ = 0, pending_ = 0;
    bool stopping_ = false;

    void worker(size_t id) {
        size_t seen = 0;
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            start_.wait(lock, [&]{ return stopping_ || seen != generation_; });
            if (stopping_) return;
            seen = generation_;
            lock.unlock();
            job_(id);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }
public:
    size_t count = 1;
    ~Workers() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        start_.notify_all();
        for (auto& t : threads_) t.join();
    }

    template<class F>
    void run(size_t n, const F& fn) {
        if (count == 1 || n < std::max<size_t>(32768, count * 4096)) {
            fn(0, n);
            return;
        }
        if (threads_.empty()) {
            threads_.reserve(count - 1);
            try {
                for (size_t id = 1; id < count; ++id)
                    threads_.emplace_back([this,id]{ worker(id); });
            } catch (const std::system_error&) {
                count = threads_.size() + 1;
            }
        }
        auto part = [&](size_t i){ fn(n*i/count, n*(i+1)/count); };
        {
            std::lock_guard<std::mutex> lock(mutex_);
            job_ = part;
            pending_ = threads_.size();
            ++generation_;
        }
        start_.notify_all();
        part(0);
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&]{ return pending_ == 0; });
        job_ = {};
    }
};

#ifdef SIG_EXTRACT_AVX2
__attribute__((target("avx2")))
inline size_t unpack_avx2(const int16_t* in, IQ* out, size_t n) {
    const auto offsets = _mm_setr_epi32(0,3,6,9);
    size_t i = 0;
    for (; i+4 <= n; i+=4) {
        const auto iq = _mm_i32gather_epi32(reinterpret_cast<const int*>(in+6*i), offsets, 4);
        const auto v = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(iq));
        _mm256_storeu_ps(reinterpret_cast<float*>(out+i), _mm256_mul_ps(v, _mm256_set1_ps(1.f/32768)));
    }
    return i;
}

// Load four alternate complex values without reading beyond the last one.
__attribute__((target("avx2")))
inline __m256 alternate(const IQ* p) {
    const float* f = reinterpret_cast<const float*>(p);
    const auto a = _mm256_castps_pd(_mm256_loadu_ps(f));
    const auto b = _mm256_castps_pd(_mm256_loadu_ps(f+6));
    return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_shuffle_pd(a,b,10), 0xd8));
}

__attribute__((target("avx2")))
inline size_t fir_avx2(const IQ* x, IQ* y, const float* h, size_t n) {
    size_t i = 0;
    for (; i+4 <= n; i+=4) {
        const IQ* p = x+2*i;
        auto sum = _mm256_mul_ps(alternate(p+14), _mm256_set1_ps(h[14]));
        for (int j=1; j<14; j+=2) {
            auto pair = _mm256_add_ps(alternate(p+j), alternate(p+28-j));
            sum = _mm256_add_ps(sum, _mm256_mul_ps(pair, _mm256_set1_ps(h[j])));
        }
        _mm256_storeu_ps(reinterpret_cast<float*>(y+i), sum);
    }
    return i;
}
#endif

inline void unpack(const int16_t* in, IQ* out, size_t n, bool avx2) {
    size_t i = 0;
#ifdef SIG_EXTRACT_AVX2
    if (avx2) i = unpack_avx2(in,out,n);
#else
    (void)avx2;
#endif
    for (; i<n; ++i) out[i] = IQ(in[6*i], in[6*i+1]) * (1.f/32768);
}

inline void halfband(const IQ* x, IQ* y, const float* h, size_t n, bool avx2) {
    size_t i = 0;
#ifdef SIG_EXTRACT_AVX2
    if (avx2) i = fir_avx2(x,y,h,n);
#else
    (void)avx2;
#endif
    for (; i<n; ++i) {
        const auto* p = x+2*i;
        auto sum = p[14] * h[14];
        for (int j=1; j<14; j+=2) sum += (p[j] + p[28-j]) * h[j];
        y[i] = sum;
    }
}
}

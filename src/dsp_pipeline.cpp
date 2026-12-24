#include "dsp_kernels.hpp"
#include "dsp_pipeline.hpp"
#include "output_writer.hpp"

#include <fftw3.h>
#include <volk/volk.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <iomanip>
#include <sstream>
#include <thread>

namespace sig_extract {

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;
constexpr double kTwoPi = 2.0 * kPi;

// Modified Bessel function of the first kind, order 0 (for Kaiser window)
double bessel_i0(double x) {
    double sum = 1.0;
    double term = 1.0;
    const double half_x = 0.5 * x;
    for (int k = 1; k <= 32; ++k) {
        term *= (half_x / static_cast<double>(k));
        double add = term * term;
        sum += add;
        if (add < sum * 1e-15) break;
    }
    return sum;
}

double kaiser_beta(double atten_db) {
    if (atten_db > 50.0) {
        return 0.1102 * (atten_db - 8.7);
    } else if (atten_db >= 21.0) {
        return 0.5842 * std::pow(atten_db - 21.0, 0.4) + 0.07886 * (atten_db - 21.0);
    }
    return 0.0;
}

// VOLK-aligned RAII buffer
template <typename T>
class VolkBuffer {
public:
    VolkBuffer() = default;
    explicit VolkBuffer(size_t count) { resize(count); }
    ~VolkBuffer() { free_mem(); }

    VolkBuffer(const VolkBuffer&) = delete;
    VolkBuffer& operator=(const VolkBuffer&) = delete;

    VolkBuffer(VolkBuffer&& other) noexcept : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }
    VolkBuffer& operator=(VolkBuffer&& other) noexcept {
        if (this != &other) {
            free_mem();
            ptr_ = other.ptr_;
            size_ = other.size_;
            other.ptr_ = nullptr;
            other.size_ = 0;
        }
        return *this;
    }

    void resize(size_t count) {
        if (count <= size_ && ptr_ != nullptr) {
            return;
        }
        free_mem();
        if (count > 0) {
            const size_t align = std::max<size_t>(volk_get_alignment(), 64);
            ptr_ = static_cast<T*>(volk_malloc(count * sizeof(T), align));
            std::memset(static_cast<void*>(ptr_), 0, count * sizeof(T));
            size_ = count;
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    size_t size() const { return size_; }

private:
    void free_mem() {
        if (ptr_) {
            volk_free(ptr_);
            ptr_ = nullptr;
            size_ = 0;
        }
    }

    T* ptr_ = nullptr;
    size_t size_ = 0;
};

// Stage A: Stateful 2x half-band decimator with a general VOLK fallback
class FirDecim2Stage {
public:
    void init(const std::vector<float>& taps) {
        L_ = taps.size();
        taps_.resize(L_);
        for (size_t i = 0; i < L_; ++i) {
            taps_.data()[i] = taps[i];
        }
        // The windowed sinc has roundoff-sized zeros at even indices except
        // the center. Check the actual taps before using the specialized loop.
        halfband29_ = L_ == 29;
        for (size_t j = 0; halfband29_ && j < 14; ++j) {
            halfband29_ = taps[j] == taps[28 - j] &&
                          (j % 2 != 0 || std::abs(taps[j]) < 1e-14f);
        }
        hist_.assign(L_ - 1, std::complex<float>(0.0f, 0.0f));
        phase_ = 0;
    }

    double group_delay_in_samples() const {
        return 0.5 * static_cast<double>(L_ - 1);
    }

    void process(
        const std::complex<float>* in,
        size_t n, kernels::Workers& workers, bool avx2,
        std::vector<std::complex<float>>& out) {
        out.clear();
        if (n == 0) return;

        const size_t hist_len = L_ - 1;
        const size_t prefix = halfband29_ ? std::min(n, hist_len) : n;
        work_.resize(hist_len + prefix);
        std::memcpy(work_.data(), hist_.data(), hist_len * sizeof(std::complex<float>));
        std::memcpy(work_.data() + hist_len, in, prefix * sizeof(std::complex<float>));

        const size_t est_out = (n > phase_) ? ((n - phase_ + 1) / 2) : 0;
        out.resize(est_out);

        size_t out_idx = 0;
        size_t i = phase_;
        const auto* src = reinterpret_cast<const lv_32fc_t*>(work_.data());
        auto* dst = reinterpret_cast<lv_32fc_t*>(out.data());
        const unsigned int taps_len = static_cast<unsigned int>(L_);

        if (halfband29_) {
            // Only windows straddling a block boundary need the history copy.
            const size_t head = (prefix + 1 - phase_) / 2;
            if (head) kernels::halfband(src + phase_, dst, taps_.data(), head, avx2);
            if (head < est_out) {
                const auto* first = in + (phase_ + 2*head - hist_len);
                workers.run(est_out - head, [&](size_t begin, size_t end) {
                    kernels::halfband(first + 2*begin, dst + head + begin,
                                      taps_.data(), end - begin, avx2);
                });
            }
            out_idx = est_out;
            i += 2 * est_out;
        } else {
            for (; i < n; i += 2) {
                volk_32fc_32f_dot_prod_32fc(&dst[out_idx++], src + i, taps_.data(), taps_len);
            }
        }
        out.resize(out_idx);
        phase_ = i - n;

        // Save trailing hist_len samples for next block
        std::memcpy(hist_.data(), n >= hist_len ? in + (n - hist_len) : work_.data() + n, hist_len * sizeof(std::complex<float>));
    }

private:
    bool halfband29_ = false;
    size_t L_ = 0;
    VolkBuffer<float> taps_;
    VolkBuffer<std::complex<float>> work_;
    std::vector<std::complex<float>> hist_;
    size_t phase_ = 0;
};

// Stage B: Stateful FFTW3f Overlap-Save FIR Filter with optional exact integer decimation
class OverlapSaveFilter {
public:
    ~OverlapSaveFilter() { destroy(); }

    bool init(const std::vector<float>& taps, int decim_factor) {
        destroy();
        L_ = taps.size();
        decim_ = std::max(1, decim_factor);
        overlap_ = L_ - 1;

        // Pick power-of-2 FFT size >= 4 * L_ (minimum 4096 for good amortization)
        n_fft_ = 4096;
        while (n_fft_ < 4 * L_) {
            n_fft_ *= 2;
        }
        block_valid_ = n_fft_ - overlap_;

        in_buf_ = fftwf_alloc_complex(n_fft_);
        freq_buf_ = fftwf_alloc_complex(n_fft_);
        out_buf_ = fftwf_alloc_complex(n_fft_);
        H_buf_ = fftwf_alloc_complex(n_fft_);
        if (!in_buf_ || !freq_buf_ || !out_buf_ || !H_buf_) {
            destroy();
            return false;
        }

        std::memset(in_buf_, 0, n_fft_ * sizeof(fftwf_complex));
        std::memset(freq_buf_, 0, n_fft_ * sizeof(fftwf_complex));
        std::memset(out_buf_, 0, n_fft_ * sizeof(fftwf_complex));
        std::memset(H_buf_, 0, n_fft_ * sizeof(fftwf_complex));

        {
            std::lock_guard<std::mutex> lk(fftw_plan_mutex());
            fwd_plan_ = fftwf_plan_dft_1d(
                static_cast<int>(n_fft_), in_buf_, freq_buf_, FFTW_FORWARD, FFTW_ESTIMATE);
            inv_plan_ = fftwf_plan_dft_1d(
                static_cast<int>(n_fft_), freq_buf_, out_buf_, FFTW_BACKWARD, FFTW_ESTIMATE);

            // Compute H = FFT(taps_padded) / n_fft_
            fftwf_complex* h_time = fftwf_alloc_complex(n_fft_);
            std::memset(h_time, 0, n_fft_ * sizeof(fftwf_complex));
            const float inv_n = 1.0f / static_cast<float>(n_fft_);
            for (size_t i = 0; i < L_; ++i) {
                h_time[i][0] = taps[i] * inv_n;
                h_time[i][1] = 0.0f;
            }
            fftwf_plan h_plan = fftwf_plan_dft_1d(
                static_cast<int>(n_fft_), h_time, H_buf_, FFTW_FORWARD, FFTW_ESTIMATE);
            fftwf_execute(h_plan);
            fftwf_destroy_plan(h_plan);
            fftwf_free(h_time);
        }

        if (!fwd_plan_ || !inv_plan_) {
            destroy();
            return false;
        }

        // Initialize overlap region with zeros (causal startup)
        std::memset(in_buf_, 0, n_fft_ * sizeof(fftwf_complex));
        fill_ = overlap_;
        decim_phase_ = 0;
        return true;
    }

    size_t fft_size() const { return n_fft_; }
    size_t tap_count() const { return L_; }
    size_t valid_block_size() const { return block_valid_; }
    double group_delay_in_samples() const { return 0.5 * static_cast<double>(L_ - 1); }

    void process(
        const std::complex<float>* in,
        size_t n,
        std::vector<std::complex<float>>& out) {
        out.clear();
        if (n == 0) return;

        size_t pos = 0;
        auto* in_c = reinterpret_cast<std::complex<float>*>(in_buf_);
        const auto* out_c = reinterpret_cast<const std::complex<float>*>(out_buf_);
        auto* freq_v = reinterpret_cast<lv_32fc_t*>(freq_buf_);
        const auto* H_v = reinterpret_cast<const lv_32fc_t*>(H_buf_);

        while (pos < n) {
            const size_t space = n_fft_ - fill_;
            const size_t take = std::min(space, n - pos);
            std::memcpy(in_c + fill_, in + pos, take * sizeof(std::complex<float>));
            fill_ += take;
            pos += take;

            if (fill_ == n_fft_) {
                fftwf_execute(fwd_plan_);
                volk_32fc_x2_multiply_32fc(freq_v, freq_v, H_v, static_cast<unsigned int>(n_fft_));
                fftwf_execute(inv_plan_);

                // Valid linear convolution samples lie in out_c[overlap_ .. n_fft_ - 1]
                const std::complex<float>* valid = out_c + overlap_;
                if (decim_ == 1) {
                    out.insert(out.end(), valid, valid + block_valid_);
                } else {
                    size_t i = decim_phase_;
                    for (; i < block_valid_; i += static_cast<size_t>(decim_)) {
                        out.push_back(valid[i]);
                    }
                    decim_phase_ = i - block_valid_;
                }

                // Shift trailing overlap_ samples to start of in_buf_
                std::memmove(in_c, in_c + block_valid_, overlap_ * sizeof(std::complex<float>));
                fill_ = overlap_;
            }
        }
    }

private:
    void destroy() {
        if (fwd_plan_ || inv_plan_) {
            std::lock_guard<std::mutex> lk(fftw_plan_mutex());
            if (fwd_plan_) fftwf_destroy_plan(fwd_plan_);
            if (inv_plan_) fftwf_destroy_plan(inv_plan_);
            fwd_plan_ = nullptr;
            inv_plan_ = nullptr;
        }
        if (in_buf_) { fftwf_free(in_buf_); in_buf_ = nullptr; }
        if (freq_buf_) { fftwf_free(freq_buf_); freq_buf_ = nullptr; }
        if (out_buf_) { fftwf_free(out_buf_); out_buf_ = nullptr; }
        if (H_buf_) { fftwf_free(H_buf_); H_buf_ = nullptr; }
    }

    size_t L_ = 0;
    size_t overlap_ = 0;
    size_t n_fft_ = 0;
    size_t block_valid_ = 0;
    int decim_ = 1;
    size_t fill_ = 0;
    size_t decim_phase_ = 0;

    fftwf_complex* in_buf_ = nullptr;
    fftwf_complex* freq_buf_ = nullptr;
    fftwf_complex* out_buf_ = nullptr;
    fftwf_complex* H_buf_ = nullptr;
    fftwf_plan fwd_plan_ = nullptr;
    fftwf_plan inv_plan_ = nullptr;
};

// Stage C: Stateful Polyphase Arbitrary Fractional Resampler (256-phase linearly interpolated Kaiser-sinc)
class PolyphaseResampler {
public:
    void init(double input_rate, double output_rate) {
        step_ = input_rate / output_rate; // input samples per output sample
        step_int_ = static_cast<int64_t>(std::floor(step_));
        step_frac_ = step_ - static_cast<double>(step_int_);

        // Choose tap count and cutoff based on oversampling margin
        if (input_rate >= 1.8 * output_rate) {
            K_ = 24;
            fc_ = 0.42;
        } else {
            K_ = 48;
            fc_ = std::min(0.47, 0.5 * (output_rate / input_rate) + 0.02);
        }

        // Build (P_ + 1) phase banks so we can linearly interpolate between p and p+1
        const double beta = 9.5;
        const double i0_beta = bessel_i0(beta);
        const double center = static_cast<double>(K_ / 2 - 1);
        const double half_span = 0.5 * static_cast<double>(K_);

        taps_.resize((P_ + 1) * K_);
        for (size_t p = 0; p <= P_; ++p) {
            const double alpha = static_cast<double>(p) / static_cast<double>(P_);
            double sum = 0.0;
            float* bank = taps_.data() + p * K_;
            for (size_t k = 0; k < K_; ++k) {
                const double tau = (center + alpha) - static_cast<double>(k);
                const double u = tau / half_span;
                double w = 0.0;
                if (std::abs(u) < 1.0) {
                    w = bessel_i0(beta * std::sqrt(1.0 - u * u)) / i0_beta;
                }
                const double arg = 2.0 * fc_ * tau;
                const double sinc = (std::abs(arg) < 1e-12) ? 1.0 : (std::sin(kPi * arg) / (kPi * arg));
                const double val = 2.0 * fc_ * sinc * w;
                bank[k] = static_cast<float>(val);
                sum += val;
            }
            const float inv_sum = (sum != 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
            for (size_t k = 0; k < K_; ++k) {
                bank[k] *= inv_sum;
            }
        }

        hist_.assign(K_ - 1, std::complex<float>(0.0f, 0.0f));
        in_idx_ = 0;
        frac_ = 0.0;
    }

    double group_delay_in_samples() const {
        return static_cast<double>(K_ / 2);
    }

    void process(
        const std::complex<float>* in,
        size_t n,
        std::vector<std::complex<float>>& out) {
        out.clear();
        if (n == 0) return;

        const size_t hist_len = K_ - 1;
        work_.resize(hist_len + n);
        std::memcpy(work_.data(), hist_.data(), hist_len * sizeof(std::complex<float>));
        std::memcpy(work_.data() + hist_len, in, n * sizeof(std::complex<float>));

        const size_t est_out = static_cast<size_t>(std::ceil(static_cast<double>(n) / step_)) + 4;
        out.reserve(est_out);

        const auto* src = reinterpret_cast<const lv_32fc_t*>(work_.data());
        const unsigned int k_len = static_cast<unsigned int>(K_);
        const int64_t n_i64 = static_cast<int64_t>(n);

        while (in_idx_ < n_i64) {
            const double pos = frac_ * static_cast<double>(P_);
            size_t p = static_cast<size_t>(pos);
            if (p >= P_) p = P_ - 1;
            const float mu = static_cast<float>(pos - static_cast<double>(p));

            lv_32fc_t v0, v1;
            volk_32fc_32f_dot_prod_32fc(&v0, src + in_idx_, taps_.data() + p * K_, k_len);
            volk_32fc_32f_dot_prod_32fc(&v1, src + in_idx_, taps_.data() + (p + 1) * K_, k_len);

            const std::complex<float> c0(lv_creal(v0), lv_cimag(v0));
            const std::complex<float> c1(lv_creal(v1), lv_cimag(v1));
            out.push_back(c0 + mu * (c1 - c0));

            // Advance exact (integer + fractional) sample position
            in_idx_ += step_int_;
            frac_ += step_frac_;
            if (frac_ >= 1.0) {
                const int64_t carry = static_cast<int64_t>(std::floor(frac_));
                in_idx_ += carry;
                frac_ -= static_cast<double>(carry);
            }
        }

        // Shift index relative to next block
        in_idx_ -= n_i64;

        // Save trailing K - 1 samples for next block
        std::memcpy(hist_.data(), work_.data() + n, hist_len * sizeof(std::complex<float>));
    }

private:
    static constexpr size_t P_ = 256;
    size_t K_ = 24;
    double fc_ = 0.42;
    double step_ = 1.0;
    int64_t step_int_ = 1;
    double step_frac_ = 0.0;

    VolkBuffer<float> taps_;
    VolkBuffer<std::complex<float>> work_;
    std::vector<std::complex<float>> hist_;
    int64_t in_idx_ = 0;
    double frac_ = 0.0;
};

} // namespace

std::mutex& fftw_plan_mutex() {
    static std::mutex mtx;
    return mtx;
}

std::vector<float> design_kaiser_lowpass(
    double cutoff_norm,
    double trans_norm,
    double attenuation_db,
    int min_taps,
    int max_taps) {
    cutoff_norm = std::clamp(cutoff_norm, 1e-4, 0.495);
    trans_norm = std::clamp(trans_norm, 1e-4, 0.49);

    const double beta = kaiser_beta(attenuation_db);
    const double delta_omega = kTwoPi * trans_norm;
    int order = static_cast<int>(std::ceil((attenuation_db - 7.95) / (2.285 * delta_omega)));
    int L = order + 1;
    if ((L & 1) == 0) ++L;
    L = std::clamp(L, min_taps | 1, max_taps | 1);
    if ((L & 1) == 0) --L;

    std::vector<float> h(static_cast<size_t>(L));
    const double mid = 0.5 * static_cast<double>(L - 1);
    const double i0_beta = bessel_i0(beta);
    double sum = 0.0;

    for (int n = 0; n < L; ++n) {
        const double x = static_cast<double>(n) - mid;
        const double ratio = (mid > 0.0) ? (x / mid) : 0.0;
        const double rad = std::max(0.0, 1.0 - ratio * ratio);
        const double w = bessel_i0(beta * std::sqrt(rad)) / i0_beta;
        const double arg = 2.0 * cutoff_norm * x;
        const double sinc = (std::abs(arg) < 1e-12) ? 1.0 : (std::sin(kPi * arg) / (kPi * arg));
        const double val = 2.0 * cutoff_norm * sinc * w;
        h[static_cast<size_t>(n)] = static_cast<float>(val);
        sum += val;
    }

    const float inv_sum = (sum != 0.0) ? static_cast<float>(1.0 / sum) : 1.0f;
    for (float& v : h) v *= inv_sum;
    return h;
}

struct DspPipeline::Impl {
    kernels::Workers workers;
    bool avx2 = false;
    // DDC state
    bool needs_ddc = false;
    double norm_freq = 0.0; // -center_offset_hz / input_sample_rate
    uint64_t ddc_sample_idx = 0;
    lv_32fc_t phase_inc{1.0f, 0.0f};

    // Processing buffers
    VolkBuffer<std::complex<float>> stage0_buf;
    std::vector<std::complex<float>> ping;
    std::vector<std::complex<float>> pong;

    // Stages
    std::vector<FirDecim2Stage> decim2_stages;
    bool use_channel_filter = true;
    OverlapSaveFilter channel_filter;
    bool use_resampler = false;
    PolyphaseResampler resampler;

    // Startup group-delay skip
    uint64_t skip_remaining = 0;
};

DspPipeline::DspPipeline() : impl_(std::make_unique<Impl>()) {}
DspPipeline::~DspPipeline() = default;

bool DspPipeline::init(const DspConfig& cfg, std::string& err) {
    if (cfg.input_sample_rate <= 0.0) {
        err = "Input sample rate must be positive.";
        return false;
    }
    if (cfg.channel < 0 || cfg.channel >= static_cast<int>(kNumChannels)) {
        err = "Channel must be 0, 1, or 2.";
        return false;
    }
    if (cfg.output_sample_rate <= 0.0 || cfg.output_sample_rate > cfg.input_sample_rate) {
        err = "Output sample rate must be in (0, input_sample_rate].";
        return false;
    }
    if (std::abs(cfg.center_offset_hz) > 0.5 * cfg.input_sample_rate) {
        err = "Center frequency offset must be within [-fs/2, +fs/2].";
        return false;
    }
    if (cfg.duration_sec <= 0.0) {
        err = "Duration must be positive.";
        return false;
    }
    if (cfg.start_sec < 0.0) {
        err = "Start offset cannot be negative.";
        return false;
    }

    cfg_ = cfg;
    if (cfg_.bandwidth_hz <= 0.0 || cfg_.bandwidth_hz > cfg_.output_sample_rate) {
        cfg_.bandwidth_hz = 0.8 * cfg_.output_sample_rate;
    }

    impl_ = std::make_unique<Impl>();
    plan_ = PipelinePlan{};

    if (cfg.threads < 0 || cfg.threads > 32) {
        err = "DSP threads must be auto or 1 to 32.";
        return false;
    }
    const unsigned cpus = std::thread::hardware_concurrency();
    // Allow room for the reader and avoid splitting small memory-bound jobs.
    impl_->workers.count = cfg.threads ? cfg.threads : std::clamp(cpus / 2, 1u, 4u);
    impl_->avx2 = !cfg.portable && kernels::has_avx2();

    // 1. DDC setup
    impl_->needs_ddc = std::abs(cfg_.center_offset_hz) > 1e-6;
    impl_->norm_freq = -cfg_.center_offset_hz / cfg_.input_sample_rate;
    impl_->ddc_sample_idx = 0;
    const double dphi = kTwoPi * impl_->norm_freq;
    impl_->phase_inc = lv_cmake(static_cast<float>(std::cos(dphi)), static_cast<float>(std::sin(dphi)));

    // 2. Plan cascaded 2x decimators while cur_rate >= 4 * output_sample_rate
    double cur_rate = cfg_.input_sample_rate;
    double total_delay_sec = 0.0;

    // 2x decimation prototype: passband up to 0.125*fs, stopband from 0.375*fs -> >95 dB rejection with the half-band prototype
    const std::vector<float> taps_2x = design_kaiser_lowpass(0.25, 0.25, 95.0, 29, 31);
    while (cur_rate >= 4.0 * cfg_.output_sample_rate - 1e-6) {
        FirDecim2Stage st;
        st.init(taps_2x);
        total_delay_sec += st.group_delay_in_samples() / cur_rate;
        impl_->decim2_stages.push_back(std::move(st));
        cur_rate *= 0.5;
    }
    plan_.num_decim2_stages = static_cast<int>(impl_->decim2_stages.size());
    plan_.mid_sample_rate = cur_rate;

    // 3. Check if remaining ratio cur_rate / output_sample_rate is an exact integer (1, 2, or 3)
    const double rem_ratio = cur_rate / cfg_.output_sample_rate;
    const double nearest_int = std::round(rem_ratio);
    const bool exact_int = (nearest_int >= 1.0) &&
                           (std::abs(rem_ratio - nearest_int) < 1e-7 * nearest_int);

    plan_.final_int_decim = exact_int ? static_cast<int>(nearest_int) : 1;
    plan_.uses_fractional_resampler = !exact_int;

    // 4. Design sharp channel anti-aliasing FIR at cur_rate (FFTW3f overlap-save)
    const double f_pass = std::min(0.5 * cfg_.bandwidth_hz, 0.46 * cfg_.output_sample_rate);
    const double f_stop_target = 0.5 * cfg_.output_sample_rate;
    double trans_hz = std::max(f_stop_target - f_pass, 0.04 * cfg_.output_sample_rate);
    // If bandwidth is much narrower than output_sample_rate, use a crisp 10% transition around bandwidth
    if (cfg_.bandwidth_hz < 0.7 * cfg_.output_sample_rate) {
        trans_hz = std::max(0.08 * cfg_.bandwidth_hz, 0.02 * cfg_.output_sample_rate);
    }
    const double cutoff_hz = std::min(f_pass + 0.5 * trans_hz, 0.49 * cur_rate);

    const bool bypass_filter = (plan_.final_int_decim == 1) &&
                               (!plan_.uses_fractional_resampler) &&
                               (cfg_.bandwidth_hz >= 0.99 * cur_rate);
    impl_->use_channel_filter = !bypass_filter;

    if (impl_->use_channel_filter) {
        const double cutoff_norm = cutoff_hz / cur_rate;
        const double trans_norm = trans_hz / cur_rate;
        std::vector<float> ch_taps = design_kaiser_lowpass(cutoff_norm, trans_norm, 88.0, 31, 2047);
        if (!impl_->channel_filter.init(ch_taps, plan_.final_int_decim)) {
            err = "Failed to initialize FFTW3f overlap-save channel filter.";
            return false;
        }
        plan_.channel_filter_taps = static_cast<int>(impl_->channel_filter.tap_count());
        plan_.channel_fft_size = static_cast<int>(impl_->channel_filter.fft_size());
        total_delay_sec += impl_->channel_filter.group_delay_in_samples() / cur_rate;
    }

    // 5. Optional fractional polyphase resampler
    impl_->use_resampler = plan_.uses_fractional_resampler;
    if (impl_->use_resampler) {
        impl_->resampler.init(cur_rate, cfg_.output_sample_rate);
        total_delay_sec += impl_->resampler.group_delay_in_samples() / cur_rate;
    }

    plan_.total_group_delay_sec = total_delay_sec;
    plan_.startup_skip_out_samples = static_cast<uint64_t>(std::llround(total_delay_sec * cfg_.output_sample_rate));
    plan_.target_out_samples = static_cast<uint64_t>(std::llround(cfg_.duration_sec * cfg_.output_sample_rate));
    impl_->skip_remaining = plan_.startup_skip_out_samples;

    // Human-readable pipeline summary
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << (cfg_.input_sample_rate / 1e6) << " MSPS -> ";
    if (plan_.num_decim2_stages > 0) {
        oss << plan_.num_decim2_stages << "x(2:1 half-band FIR) -> "
            << (plan_.mid_sample_rate / 1e6) << " MSPS -> ";
    }
    if (impl_->use_channel_filter) {
        oss << "FFTW3f OLS(" << plan_.channel_filter_taps << " taps, FFT=" << plan_.channel_fft_size;
        if (plan_.final_int_decim > 1) oss << ", D=" << plan_.final_int_decim;
        oss << ")";
    }
    if (plan_.uses_fractional_resampler) {
        oss << " -> VOLK Polyphase Resampler ("
            << std::setprecision(6) << (plan_.mid_sample_rate / cfg_.output_sample_rate) << ":1)";
    }
    oss << " -> " << std::setprecision(6) << (cfg_.output_sample_rate / 1e6) << " MSPS";
    oss << " (" << (impl_->avx2 ? "AVX2" : "portable")
        << ", up to " << impl_->workers.count << " DSP threads)";
    plan_.summary = oss.str();

    return true;
}

void DspPipeline::process_interleaved(
    const int16_t* interleaved_frames,
    size_t num_frames,
    std::vector<std::complex<float>>& out) {
    if (num_frames == 0) return;

    impl_->stage0_buf.resize(num_frames);
    std::complex<float>* dst = impl_->stage0_buf.data();
    const int ch_offset = cfg_.channel * 2;
    impl_->workers.run(num_frames, [&](size_t begin, size_t end) {
        kernels::unpack(interleaved_frames + 6*begin + ch_offset,
                        dst + begin, end - begin, impl_->avx2);
    });

    process_complex(dst, num_frames, out);
}

void DspPipeline::process_complex(
    const std::complex<float>* samples,
    size_t count,
    std::vector<std::complex<float>>& out) {
    if (count == 0) return;

    impl_->stage0_buf.resize(count);
    auto* cur_ptr = impl_->stage0_buf.data();

    // 1. DDC (phase-continuous VOLK rotator with exact double-precision block re-anchoring)
    if (impl_->needs_ddc) {
        const double cycles = std::fmod(impl_->norm_freq * static_cast<double>(impl_->ddc_sample_idx), 1.0);
        const double phi0 = kTwoPi * cycles;
        lv_32fc_t phase = lv_cmake(static_cast<float>(std::cos(phi0)), static_cast<float>(std::sin(phi0)));
        volk_32fc_s32fc_x2_rotator2_32fc(
            reinterpret_cast<lv_32fc_t*>(cur_ptr),
            reinterpret_cast<const lv_32fc_t*>(samples),
            &impl_->phase_inc,
            &phase,
            static_cast<unsigned int>(count));
        impl_->ddc_sample_idx += count;
    } else if (samples != cur_ptr) {
        std::memcpy(cur_ptr, samples, count * sizeof(std::complex<float>));
    }

    const std::complex<float>* stage_in = cur_ptr;
    size_t stage_n = count;
    bool use_ping = true;

    // 2. Cascaded 2x half-band FIR decimators
    for (auto& st : impl_->decim2_stages) {
        auto& dst_vec = use_ping ? impl_->ping : impl_->pong;
        st.process(stage_in, stage_n, impl_->workers, impl_->avx2, dst_vec);
        stage_in = dst_vec.data();
        stage_n = dst_vec.size();
        use_ping = !use_ping;
        if (stage_n == 0) return;
    }

    // 3. FFTW3f Overlap-Save Channel Filter (+ optional exact integer decimation)
    if (impl_->use_channel_filter) {
        auto& dst_vec = use_ping ? impl_->ping : impl_->pong;
        impl_->channel_filter.process(stage_in, stage_n, dst_vec);
        stage_in = dst_vec.data();
        stage_n = dst_vec.size();
        use_ping = !use_ping;
        if (stage_n == 0) return;
    }

    // 4. Optional VOLK Polyphase Arbitrary Fractional Resampler
    if (impl_->use_resampler) {
        auto& dst_vec = use_ping ? impl_->ping : impl_->pong;
        impl_->resampler.process(stage_in, stage_n, dst_vec);
        stage_in = dst_vec.data();
        stage_n = dst_vec.size();
        if (stage_n == 0) return;
    }

    // 5. Discard exact startup group delay samples so output sample 0 aligns with start_sec
    size_t emit_offset = 0;
    if (impl_->skip_remaining > 0) {
        const size_t to_skip = static_cast<size_t>(std::min<uint64_t>(impl_->skip_remaining, stage_n));
        emit_offset = to_skip;
        impl_->skip_remaining -= to_skip;
    }

    const size_t emit_count = stage_n - emit_offset;
    if (emit_count == 0) return;

    const size_t prev_sz = out.size();
    out.resize(prev_sz + emit_count);
    if (std::abs(cfg_.gain_linear - 1.0f) < 1e-6f) {
        std::memcpy(out.data() + prev_sz, stage_in + emit_offset, emit_count * sizeof(std::complex<float>));
    } else {
        const float g = cfg_.gain_linear;
        for (size_t i = 0; i < emit_count; ++i) {
            out[prev_sz + i] = stage_in[emit_offset + i] * g;
        }
    }
}

void DspPipeline::flush(size_t extra_input_samples, std::vector<std::complex<float>>& out) {
    // Also push enough zeros to drain the overlap-save FFT block latency
    size_t drain_in = extra_input_samples;
    if (impl_->use_channel_filter) {
        const size_t decim_before_ols = static_cast<size_t>(1ULL << plan_.num_decim2_stages);
        const size_t ols_drain = (impl_->channel_filter.fft_size() + 64) * decim_before_ols;
        drain_in = std::max(drain_in, ols_drain);
    } else {
        drain_in = std::max<size_t>(drain_in, 4096);
    }

    constexpr size_t kChunk = 65536;
    std::vector<std::complex<float>> zeros(kChunk, std::complex<float>(0.0f, 0.0f));
    while (drain_in > 0) {
        const size_t n = std::min(kChunk, drain_in);
        process_complex(zeros.data(), n, out);
        drain_in -= n;
    }
}

bool run_extraction(
    const std::vector<std::filesystem::path>& chunk_paths,
    const DspConfig& cfg,
    OutputWriter& writer,
    std::atomic<bool>* cancel_flag,
    const std::function<void(const ExtractProgress&)>& on_progress,
    ExtractProgress& final_stats,
    std::string& err) {
    ChunkStreamReader reader;
    if (!reader.open(chunk_paths, err)) {
        return false;
    }

    DspPipeline pipe;
    if (!pipe.init(cfg, err)) {
        return false;
    }

    const uint64_t start_frame = static_cast<uint64_t>(std::llround(cfg.start_sec * cfg.input_sample_rate));
    if (start_frame >= reader.total_frames()) {
        err = "Start time exceeds total recording duration.";
        return false;
    }

    if (!reader.seek_frame(start_frame, err)) {
        return false;
    }

    const uint64_t target_out = pipe.plan().target_out_samples;
    // Estimate input frames needed: duration + group delay + overlap-save pipeline fill margin
    const double extra_sec = pipe.plan().total_group_delay_sec + 0.005;
    const uint64_t needed_in_frames = static_cast<uint64_t>(
        std::ceil((cfg.duration_sec + extra_sec) * cfg.input_sample_rate));
    const uint64_t avail_frames = reader.total_frames() - start_frame;
    const uint64_t frames_to_read = std::min(needed_in_frames, avail_frames);
    const uint64_t est_bytes = frames_to_read * kBytesPerFrame;

    // 2-thread producer/consumer ring buffer to overlap multi-GB chunk disk I/O with SIMD DSP
    constexpr size_t kBlockFrames = 262144; // 262,144 frames = 3 MiB per block
    constexpr size_t kRingSlots = 4;

    struct RawBlock {
        std::vector<int16_t> data;
        size_t frames = 0;
    };

    std::mutex mtx;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::deque<RawBlock> ready_q;
    std::deque<RawBlock> free_q;
    for (size_t i = 0; i < kRingSlots; ++i) {
        RawBlock b;
        b.data.resize(kBlockFrames * 6);
        free_q.push_back(std::move(b));
    }

    bool reader_done = false;
    bool reader_error = false;
    std::string reader_err_msg;
    std::atomic<bool> stop_reader{false};

    std::thread reader_thread([&]() {
        uint64_t remaining = frames_to_read;
        while (remaining > 0 && !stop_reader.load(std::memory_order_relaxed)) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                break;
            }
            RawBlock blk;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv_not_full.wait(lk, [&]() {
                    return !free_q.empty() || stop_reader.load(std::memory_order_relaxed) ||
                           (cancel_flag && cancel_flag->load(std::memory_order_relaxed));
                });
                if (stop_reader.load(std::memory_order_relaxed) ||
                    (cancel_flag && cancel_flag->load(std::memory_order_relaxed))) {
                    break;
                }
                blk = std::move(free_q.front());
                free_q.pop_front();
            }

            const size_t want = static_cast<size_t>(std::min<uint64_t>(kBlockFrames, remaining));
            std::string local_err;
            const size_t got = reader.read_frames(blk.data.data(), want, local_err);
            if (!local_err.empty()) {
                std::lock_guard<std::mutex> lk(mtx);
                reader_error = true;
                reader_err_msg = local_err;
                reader_done = true;
                cv_not_empty.notify_all();
                return;
            }
            if (got == 0) {
                std::lock_guard<std::mutex> lk(mtx);
                free_q.push_back(std::move(blk));
                break;
            }
            blk.frames = got;
            remaining -= got;

            {
                std::lock_guard<std::mutex> lk(mtx);
                ready_q.push_back(std::move(blk));
            }
            cv_not_empty.notify_one();
        }

        {
            std::lock_guard<std::mutex> lk(mtx);
            reader_done = true;
        }
        cv_not_empty.notify_all();
    });

    const auto t_start = std::chrono::steady_clock::now();
    auto t_last_cb = t_start;
    uint64_t total_bytes_read = 0;
    uint64_t total_out_written = 0;
    std::vector<std::complex<float>> out_buf;
    out_buf.reserve(65536);

    bool ok = true;
    bool cancelled = false;

    while (total_out_written < target_out) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            cancelled = true;
            break;
        }

        RawBlock blk;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv_not_empty.wait(lk, [&]() {
                return !ready_q.empty() || reader_done ||
                       (cancel_flag && cancel_flag->load(std::memory_order_relaxed));
            });
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                cancelled = true;
                break;
            }
            if (ready_q.empty()) {
                if (reader_error) {
                    ok = false;
                    err = reader_err_msg;
                }
                break;
            }
            blk = std::move(ready_q.front());
            ready_q.pop_front();
        }

        out_buf.clear();
        pipe.process_interleaved(blk.data.data(), blk.frames, out_buf);
        total_bytes_read += static_cast<uint64_t>(blk.frames) * kBytesPerFrame;

        {
            std::lock_guard<std::mutex> lk(mtx);
            free_q.push_back(std::move(blk));
        }
        cv_not_full.notify_one();

        if (!out_buf.empty()) {
            const uint64_t rem_out = target_out - total_out_written;
            const size_t to_write = static_cast<size_t>(std::min<uint64_t>(out_buf.size(), rem_out));
            if (!writer.write(out_buf.data(), to_write, err)) {
                ok = false;
                break;
            }
            total_out_written += to_write;
        }

        const auto now = std::chrono::steady_clock::now();
        if (on_progress && std::chrono::duration<double>(now - t_last_cb).count() >= 0.1) {
            t_last_cb = now;
            ExtractProgress p;
            p.bytes_read = total_bytes_read;
            p.total_input_bytes_est = est_bytes;
            p.out_samples_written = total_out_written;
            p.target_out_samples = target_out;
            p.clipped_samples = writer.clipped_samples();
            p.elapsed_sec = std::chrono::duration<double>(now - t_start).count();
            p.percent = (target_out > 0)
                            ? std::min(100.0, 100.0 * static_cast<double>(total_out_written) /
                                                  static_cast<double>(target_out))
                            : 100.0;
            p.throughput_mb_s = (p.elapsed_sec > 1e-6)
                                    ? (static_cast<double>(total_bytes_read) / (1024.0 * 1024.0) / p.elapsed_sec)
                                    : 0.0;
            p.eta_sec = (p.percent > 0.1) ? (p.elapsed_sec * (100.0 - p.percent) / p.percent) : 0.0;
            on_progress(p);
        }
    }

    // Signal reader thread to stop and join
    stop_reader.store(true, std::memory_order_relaxed);
    cv_not_full.notify_all();
    reader_thread.join();

    if (cancelled) {
        err = "Extraction cancelled by user.";
        return false;
    }
    if (!ok) {
        return false;
    }

    // Drain filter delay lines if we still need remaining samples to match exact target_out
    if (total_out_written < target_out) {
        out_buf.clear();
        const size_t extra_in = static_cast<size_t>(
            std::ceil(pipe.plan().total_group_delay_sec * cfg.input_sample_rate)) + 8192;
        pipe.flush(extra_in, out_buf);
        if (!out_buf.empty()) {
            const uint64_t rem_out = target_out - total_out_written;
            const size_t to_write = static_cast<size_t>(std::min<uint64_t>(out_buf.size(), rem_out));
            if (!writer.write(out_buf.data(), to_write, err)) {
                return false;
            }
            total_out_written += to_write;
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    final_stats.bytes_read = total_bytes_read;
    final_stats.total_input_bytes_est = est_bytes;
    final_stats.out_samples_written = total_out_written;
    final_stats.target_out_samples = target_out;
    final_stats.clipped_samples = writer.clipped_samples();
    final_stats.elapsed_sec = std::chrono::duration<double>(t_end - t_start).count();
    final_stats.percent = 100.0;
    final_stats.throughput_mb_s = (final_stats.elapsed_sec > 1e-6)
                                      ? (static_cast<double>(total_bytes_read) / (1024.0 * 1024.0) / final_stats.elapsed_sec)
                                      : 0.0;
    final_stats.eta_sec = 0.0;

    if (on_progress) {
        on_progress(final_stats);
    }

    return true;
}

} // namespace sig_extract

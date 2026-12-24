#pragma once

#include <atomic>
#include <complex>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "chunk_reader.hpp"

namespace sig_extract {

// Global mutex protecting FFTW3f plan creation/destruction (FFTW planning is not thread-safe)
std::mutex& fftw_plan_mutex();

struct DspConfig {
    int threads = 0; // 0 selects automatically, includes the caller
    bool portable = false; // Disable custom AVX2 kernels
    double input_sample_rate = 64e6;    // Hz (default 64 MSPS)
    int channel = 0;                    // 0, 1, or 2
    double center_offset_hz = 0.0;      // Hz relative to channel center [-fs/2, +fs/2]
    double output_sample_rate = 1e6;    // Hz (integer divisor OR arbitrary fractional rate)
    double bandwidth_hz = 0.0;          // Passband width in Hz (0 = auto 0.8 * output_sample_rate)
    double start_sec = 0.0;             // Start time offset in seconds
    double duration_sec = 1.0;          // Duration to extract in seconds
    float gain_linear = 1.0f;           // Linear gain applied before output (useful for ci16)
};

struct PipelinePlan {
    int num_decim2_stages = 0;
    double mid_sample_rate = 0.0;
    int final_int_decim = 1;
    bool uses_fractional_resampler = false;
    int channel_filter_taps = 0;
    int channel_fft_size = 0;
    double total_group_delay_sec = 0.0;
    uint64_t startup_skip_out_samples = 0;
    uint64_t target_out_samples = 0;
    std::string summary;
};

struct ExtractProgress {
    uint64_t bytes_read = 0;
    uint64_t total_input_bytes_est = 0;
    uint64_t out_samples_written = 0;
    uint64_t target_out_samples = 0;
    uint64_t clipped_samples = 0;
    double percent = 0.0;
    double elapsed_sec = 0.0;
    double throughput_mb_s = 0.0;
    double eta_sec = 0.0;
};

// Design a symmetric Type-I linear-phase Kaiser-windowed low-pass FIR filter.
// cutoff_norm and trans_norm are normalized to the filter's sample rate (in (0, 0.5)).
std::vector<float> design_kaiser_lowpass(
    double cutoff_norm,
    double trans_norm,
    double attenuation_db = 88.0,
    int min_taps = 15,
    int max_taps = 2047);

// Stateful multi-stage streaming DSP pipeline:
//   Interleaved 3-ch ci16 -> Channel Select + ci16->cf32 -> VOLK Phase-Continuous DDC
//   -> Cascaded half-band 2x FIR Decimators -> FFTW3f Overlap-Save Channel Filter
//   -> Optional VOLK Polyphase Arbitrary Fractional Resampler
class DspPipeline {
public:
    DspPipeline();
    ~DspPipeline();

    DspPipeline(const DspPipeline&) = delete;
    DspPipeline& operator=(const DspPipeline&) = delete;

    bool init(const DspConfig& cfg, std::string& err);
    const PipelinePlan& plan() const { return plan_; }
    const DspConfig& config() const { return cfg_; }

    // Process a block of `num_frames` 3-channel interleaved ci16 frames (6 * num_frames int16s).
    // Appends decimated/resampled cf32 samples to `out`.
    void process_interleaved(
        const int16_t* interleaved_frames,
        size_t num_frames,
        std::vector<std::complex<float>>& out);

    // Process a block of single-channel cf32 samples directly (useful for unit testing).
    void process_complex(
        const std::complex<float>* samples,
        size_t count,
        std::vector<std::complex<float>>& out);

    // Flush remaining buffered samples through the filter delay lines by feeding zeros.
    void flush(size_t extra_input_samples, std::vector<std::complex<float>>& out);

private:
    struct Impl;
    DspConfig cfg_;
    PipelinePlan plan_;
    std::unique_ptr<Impl> impl_;
};

// High-level 2-thread (reader + DSP/writer) extraction runner across multi-chunk streams.
class OutputWriter; // forward decl

bool run_extraction(
    const std::vector<std::filesystem::path>& chunk_paths,
    const DspConfig& cfg,
    OutputWriter& writer,
    std::atomic<bool>* cancel_flag,
    const std::function<void(const ExtractProgress&)>& on_progress,
    ExtractProgress& final_stats,
    std::string& err);

} // namespace sig_extract

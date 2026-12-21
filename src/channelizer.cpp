#include "channelizer.hpp"
#include <fftw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>

namespace sig_extract {
namespace {
constexpr int bins = 320, rate = 200000, fs = bins * rate;
constexpr int delay = 16 * bins, batch = 1024;
using IQ = std::complex<float>;

struct Bank {
    IQ phases[bins], spectrum[bins];
    fftwf_plan fft;
    const std::vector<float> taps = design_kaiser_lowpass(
        0.5 / bins, 0.2 / bins, 88, 2 * delay + 1, 2 * delay + 1);

    Bank() {
        std::lock_guard<std::mutex> lock(fftw_plan_mutex());
        fft = fftwf_plan_dft_1d(bins, reinterpret_cast<fftwf_complex*>(phases),
            reinterpret_cast<fftwf_complex*>(spectrum), FFTW_FORWARD, FFTW_ESTIMATE);
    }
    ~Bank() {
        std::lock_guard<std::mutex> lock(fftw_plan_mutex());
        if (fft) fftwf_destroy_plan(fft);
    }
    void analyze(const IQ* window) {
        // Fold the centered FIR by residue modulo 320. The delay is a whole
        // number of hops, so every FFT has the same phase reference.
        std::fill_n(phases, bins, IQ{});
        for (int i = 0; i < 2 * delay; i += bins)
            for (int p = 0; p < bins; ++p)
                phases[p] += window[i+p] * taps[i+p];
        phases[0] += window[2 * delay] * taps.back();
        fftwf_execute(fft);
    }
};

double center(double offset, int index) {
    double f = offset + (index - bins / 2) * rate;
    if (f < -fs / 2) f += fs;
    if (f >= fs / 2) f -= fs;
    return f;
}
}

bool plan_channelizer(const DspConfig& cfg, PipelinePlan& plan, std::string& err) {
    if (cfg.input_sample_rate != fs || cfg.channel < 0 || cfg.channel > 2 ||
        !(std::abs(cfg.center_offset_hz) <= fs / 2)) {
        err = "Channelizer requires 64 MSPS, input 0–2 and offset within ±32 MHz.";
        return false;
    }
    if (!(cfg.start_sec >= 0 && cfg.start_sec < 1e11 &&
          cfg.duration_sec * rate >= 0.5 && cfg.duration_sec < 1e11) ||
        !std::isfinite(cfg.gain_linear)) {
        err = "Invalid start, duration or gain. Request at least one output sample.";
        return false;
    }
    plan.target_out_samples = std::llround(cfg.duration_sec * rate);
    plan.channel_filter_taps = 2 * delay + 1;
    plan.channel_fft_size = bins;
    plan.summary = "320-channel polyphase FFT • 200 kS/s per channel";
    return true;
}

bool run_channelizer(const std::vector<std::filesystem::path>& paths, DspConfig cfg,
    OutputConfig output, std::atomic<bool>* cancel,
    const std::function<void(const ExtractProgress&)>& progress,
    ExtractProgress& stats, std::string& err) {
    PipelinePlan plan;
    ChunkStreamReader reader;
    if (!plan_channelizer(cfg, plan, err) || !reader.open(paths, err)) return false;
    const uint64_t start = std::llround(cfg.start_sec * fs);
    const uint64_t count = plan.target_out_samples;
    if (start >= reader.total_frames() ||
        std::llround(cfg.duration_sec * fs) > static_cast<int64_t>(reader.total_frames() - start)) {
        err = "Requested interval exceeds recording duration.";
        return false;
    }
    const uint64_t history = std::min<uint64_t>(start, delay);
    if (!reader.seek_frame(start - history, err)) return false;
    Bank bank;
    if (!bank.fft) { err = "Cannot create FFT plan."; return false; }
    if (cancel && cancel->load()) { err = "Channelization cancelled."; return false; }
    const auto dir = output.output_path;
    std::error_code ec;
    if (!std::filesystem::create_directories(dir, ec)) {
        err = "Choose a new output directory. " + (ec ? ec.message() : "Path already exists.");
        return false;
    }
    const double offset = cfg.center_offset_hz;
    cfg.output_sample_rate = rate;
    cfg.bandwidth_hz = rate;
    output.buffer_bytes = 64 * 1024; // Limit aggregate buffering across 320 files.
    std::vector<OutputWriter> writers(bins);
    for (int k = 0; k < bins; ++k) {
        output.output_path = dir / ("ch_" + std::to_string(1000 + k).substr(1));
        cfg.center_offset_hz = center(offset, k);
        if (!writers[k].open(output, cfg, err)) return false;
    }

    std::vector<IQ> input(batch * bins + 2 * delay), out(batch * bins);
    std::vector<int16_t> raw(input.size() * 6);
    size_t kept = delay - history; // zero padding before recording
    const double step = -6.283185307179586 * offset / fs;
    const auto begin = std::chrono::steady_clock::now();
    stats = {};
    stats.target_out_samples = count;
    stats.total_input_bytes_est = count * bins * kBytesPerFrame;
    for (uint64_t pos = 0; pos < count; pos += batch) {
        if (cancel && cancel->load()) { err = "Channelization cancelled."; return false; }
        const size_t n = std::min<uint64_t>(batch, count - pos);
        const size_t end = n * bins + 2 * delay;
        const size_t take = std::min<uint64_t>(end - kept, reader.total_frames() - reader.current_frame());
        if (take && reader.read_frames(raw.data(), take, err) != take) {
            if (err.empty()) err = "Short input read.";
            return false;
        }
        // Re-anchor the grid oscillator periodically to bound float drift.
        IQ rot, inc = std::polar(1.0f, static_cast<float>(step));
        for (size_t i = 0; i < take; ++i) {
            const auto* s = raw.data() + 6*i + 2*cfg.channel;
            IQ x = IQ(s[0], s[1]) * (cfg.gain_linear / 32768.f);
            if (offset != 0) {
                if (i % 512 == 0)
                    rot = std::polar(1.0, step * (static_cast<double>(pos*bins + kept + i) - delay));
                x *= rot;
                rot *= inc;
            }
            input[kept+i] = x;
        }
        std::fill(input.begin()+kept+take, input.begin()+end, IQ{});
        for (size_t j = 0; j < n; ++j) {
            bank.analyze(input.data() + j*bins);
            for (int k = 0; k < bins; ++k)
                out[k*batch+j] = bank.spectrum[(k + bins/2) % bins];
        }
        kept = 2 * delay;
        if (pos+n < count) std::copy_n(input.data()+n*bins, kept, input.data());
        stats.clipped_samples = 0;
        for (int k = 0; k < bins; ++k) {
            if (!writers[k].write(out.data()+k*batch, n, err)) return false;
            stats.clipped_samples += writers[k].clipped_samples();
        }
        stats.bytes_read += take * kBytesPerFrame;
        stats.out_samples_written = pos+n;
        stats.percent = 100.0 * (pos+n) / count;
        stats.elapsed_sec = std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        stats.throughput_mb_s = stats.bytes_read / 1e6 / stats.elapsed_sec;
        stats.eta_sec = stats.elapsed_sec * (count-pos-n) / (pos+n);
        if (progress) progress(stats);
    }
    if (cancel && cancel->load()) { err = "Channelization cancelled."; return false; }
    for (auto& writer : writers)
        if (!writer.finalize(plan, paths, err)) return false;
    std::ofstream csv(dir / "channels.csv");
    csv << "channel,offset_hz,frequency_hz,sample_rate_hz,file\n" << std::setprecision(16);
    for (int k = 0; k < bins; ++k) {
        double f = center(offset, k);
        csv << k << ',' << f << ',' << f + output.rf_center_freq_hz << ',' << rate
            << ',' << writers[k].data_path().filename().string() << '\n';
    }
    csv.close();
    if (!csv) { err = "Cannot write channels.csv."; return false; }
    return true;
}
}

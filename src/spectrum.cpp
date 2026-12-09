#include "spectrum.hpp"
#include "chunk_reader.hpp"
#include "dsp_pipeline.hpp"

#include <fftw3.h>
#include <volk/volk.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace sig_extract {

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

std::FILE* open_file_rb(const std::filesystem::path& p) {
#ifdef _WIN32
    return _wfopen(p.wstring().c_str(), L"rb");
#else
    return std::fopen(p.c_str(), "rb");
#endif
}

// Downsample `src` of length `src_n` to `dst_n` using peak-hold so narrowband signals stay visible
std::vector<float> downsample_peak_hold(const std::vector<float>& src, int dst_n) {
    const size_t src_n = src.size();
    if (dst_n <= 0 || static_cast<size_t>(dst_n) >= src_n) {
        return src;
    }
    const size_t out_n = static_cast<size_t>(dst_n);
    std::vector<float> dst(out_n, -200.0f);
    for (size_t i = 0; i < out_n; ++i) {
        const size_t b0 = (static_cast<uint64_t>(i) * src_n) / out_n;
        const size_t b1 = std::max<size_t>(b0 + 1, (static_cast<uint64_t>(i + 1) * src_n) / out_n);
        float mx = src[b0];
        for (size_t b = b0 + 1; b < b1 && b < src_n; ++b) {
            if (src[b] > mx) mx = src[b];
        }
        dst[i] = mx;
    }
    return dst;
}

} // namespace

bool compute_chunk_spectrum(
    const std::vector<std::filesystem::path>& chunk_paths,
    int channel,
    double input_sample_rate,
    double start_sec,
    int fft_size,
    int num_rows,
    int out_psd_bins,
    int out_wf_bins,
    SpectrumResult& result,
    std::string& err) {
    if (channel < 0 || channel >= static_cast<int>(kNumChannels)) {
        err = "Invalid channel (must be 0, 1, or 2).";
        return false;
    }
    fft_size = std::clamp(fft_size, 256, 1048576);
    num_rows = std::clamp(num_rows, 1, 256);
    out_psd_bins = std::clamp(out_psd_bins, 64, 32768);
    out_wf_bins = std::clamp(out_wf_bins, 64, 2048);

    ChunkStreamReader reader;
    if (!reader.open(chunk_paths, err)) {
        return false;
    }

    const uint64_t total_frames = reader.total_frames();
    if (total_frames < static_cast<uint64_t>(fft_size)) {
        err = "Recording is shorter than one FFT window.";
        return false;
    }

    uint64_t start_frame = static_cast<uint64_t>(std::llround(std::max(0.0, start_sec) * input_sample_rate));
    const uint64_t max_start = total_frames - static_cast<uint64_t>(fft_size);
    if (start_frame > max_start) start_frame = max_start;

    if (!reader.seek_frame(start_frame, err)) {
        return false;
    }

    const uint64_t avail_rows = (total_frames - start_frame) / static_cast<uint64_t>(fft_size);
    // Keep total preview read bounded (~4M frames / ~48 MB) so 256k-1M FFT stays fast
    constexpr uint64_t kMaxPreviewFrames = 4ULL * 1024ULL * 1024ULL;
    const uint64_t budget_rows = std::max<uint64_t>(1, kMaxPreviewFrames / static_cast<uint64_t>(fft_size));
    const int actual_rows = static_cast<int>(std::min<uint64_t>(
        std::min<uint64_t>(static_cast<uint64_t>(num_rows), avail_rows),
        budget_rows));
    if (actual_rows <= 0) {
        err = "Not enough samples at selected start time for FFT.";
        return false;
    }

    // Build Hann window and compute coherent gain normalization
    std::vector<float> win(static_cast<size_t>(fft_size));
    double win_sum = 0.0;
    for (int i = 0; i < fft_size; ++i) {
        const double w = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(fft_size)));
        win[static_cast<size_t>(i)] = static_cast<float>(w);
        win_sum += w;
    }
    const float inv_norm_sq = static_cast<float>(1.0 / (win_sum * win_sum));

    fftwf_complex* in_buf = fftwf_alloc_complex(static_cast<size_t>(fft_size));
    fftwf_complex* out_buf = fftwf_alloc_complex(static_cast<size_t>(fft_size));
    if (!in_buf || !out_buf) {
        if (in_buf) fftwf_free(in_buf);
        if (out_buf) fftwf_free(out_buf);
        err = "Failed to allocate FFT buffers.";
        return false;
    }

    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(fftw_plan_mutex());
        plan = fftwf_plan_dft_1d(fft_size, in_buf, out_buf, FFTW_FORWARD, FFTW_ESTIMATE);
    }
    if (!plan) {
        fftwf_free(in_buf);
        fftwf_free(out_buf);
        err = "Failed to create FFTW3f plan.";
        return false;
    }

    std::vector<int16_t> raw_frames(static_cast<size_t>(fft_size) * 6);
    std::vector<float> mag_sq(static_cast<size_t>(fft_size));
    std::vector<double> avg_power(static_cast<size_t>(fft_size), 0.0);
    std::vector<float> row_db_full(static_cast<size_t>(fft_size));
    std::vector<std::vector<float>> wf_rows_db;
    wf_rows_db.reserve(static_cast<size_t>(actual_rows));

    const int ch_off = channel * 2;
    constexpr float kScale = 1.0f / 32768.0f;
    const int half = fft_size / 2;

    int rows_done = 0;
    for (int r = 0; r < actual_rows; ++r) {
        const size_t got = reader.read_frames(raw_frames.data(), static_cast<size_t>(fft_size), err);
        if (!err.empty()) break;
        if (got < static_cast<size_t>(fft_size)) break;

        for (int i = 0; i < fft_size; ++i) {
            const int16_t* f = raw_frames.data() + static_cast<size_t>(i) * 6 + ch_off;
            const float w = win[static_cast<size_t>(i)] * kScale;
            in_buf[i][0] = static_cast<float>(f[0]) * w;
            in_buf[i][1] = static_cast<float>(f[1]) * w;
        }

        fftwf_execute(plan);
        volk_32fc_magnitude_squared_32f(
            mag_sq.data(),
            reinterpret_cast<const lv_32fc_t*>(out_buf),
            static_cast<unsigned int>(fft_size));

        // FFT-shift: [-fs/2 .. 0 .. +fs/2)
        for (int i = 0; i < fft_size; ++i) {
            const int src_i = (i + half) % fft_size;
            const float p = mag_sq[static_cast<size_t>(src_i)] * inv_norm_sq;
            avg_power[static_cast<size_t>(i)] += static_cast<double>(p);
            row_db_full[static_cast<size_t>(i)] = 10.0f * std::log10(std::max(p, 1e-16f));
        }

        wf_rows_db.push_back(downsample_peak_hold(row_db_full, out_wf_bins));
        ++rows_done;
    }

    {
        std::lock_guard<std::mutex> lk(fftw_plan_mutex());
        fftwf_destroy_plan(plan);
    }
    fftwf_free(in_buf);
    fftwf_free(out_buf);

    if (!err.empty() || rows_done == 0) {
        if (err.empty()) err = "Failed to compute FFT rows.";
        return false;
    }

    std::vector<float> psd_full(static_cast<size_t>(fft_size));
    float min_db = 0.0f;
    float max_db = -200.0f;
    const double inv_rows = 1.0 / static_cast<double>(rows_done);
    for (int i = 0; i < fft_size; ++i) {
        const float p = static_cast<float>(avg_power[static_cast<size_t>(i)] * inv_rows);
        const float db = 10.0f * std::log10(std::max(p, 1e-16f));
        psd_full[static_cast<size_t>(i)] = db;
        if (db < min_db) min_db = db;
        if (db > max_db) max_db = db;
    }

    // Nice auto-range for waterfall display
    const float wf_min = std::max(-140.0f, std::floor((min_db - 5.0f) / 5.0f) * 5.0f);
    const float wf_max = std::min(5.0f, std::ceil((max_db + 5.0f) / 5.0f) * 5.0f);
    const float wf_span = std::max(10.0f, wf_max - wf_min);

    result.sample_rate = input_sample_rate;
    result.start_sec = static_cast<double>(start_frame) / input_sample_rate;
    result.span_sec = (static_cast<double>(rows_done) * static_cast<double>(fft_size)) / input_sample_rate;
    result.channel = channel;
    result.fft_size = fft_size;
    result.psd_db = downsample_peak_hold(psd_full, out_psd_bins);
    result.psd_bins = static_cast<int>(result.psd_db.size());
    result.waterfall_rows = rows_done;
    result.waterfall_bins = static_cast<int>(wf_rows_db[0].size());
    result.min_db = wf_min;
    result.max_db = wf_max;
    result.waterfall_u8.resize(static_cast<size_t>(result.waterfall_rows * result.waterfall_bins));

    for (int r = 0; r < result.waterfall_rows; ++r) {
        const auto& row = wf_rows_db[static_cast<size_t>(r)];
        for (int c = 0; c < result.waterfall_bins; ++c) {
            const float norm = std::clamp((row[static_cast<size_t>(c)] - wf_min) / wf_span, 0.0f, 1.0f);
            result.waterfall_u8[static_cast<size_t>(r * result.waterfall_bins + c)] =
                static_cast<uint8_t>(std::lrintf(norm * 255.0f));
        }
    }

    return true;
}

bool compute_output_spectrum(
    const std::filesystem::path& file_path,
    OutputFormat format,
    double sample_rate,
    int fft_size,
    int out_psd_bins,
    SpectrumResult& result,
    std::string& err) {
    fft_size = std::clamp(fft_size, 256, 1048576);
    out_psd_bins = std::clamp(out_psd_bins, 64, 32768);

    // Gracefully reduce FFT size if output file is shorter than requested FFT window
    std::error_code ec;
    const uint64_t file_bytes = std::filesystem::file_size(file_path, ec);
    const uint64_t bytes_per_sample = (format == OutputFormat::CF32) ? 8ULL : 4ULL;
    if (!ec && file_bytes >= bytes_per_sample * 256ULL) {
        const uint64_t file_samples = file_bytes / bytes_per_sample;
        while (fft_size > 256 && static_cast<uint64_t>(fft_size) > file_samples) {
            fft_size /= 2;
        }
    }

    std::FILE* fp = open_file_rb(file_path);
    if (!fp) {
        err = "Failed to open output file for spectrum preview: " + file_path.string();
        return false;
    }

    std::vector<float> win(static_cast<size_t>(fft_size));
    double win_sum = 0.0;
    for (int i = 0; i < fft_size; ++i) {
        const double w = 0.5 * (1.0 - std::cos(kTwoPi * static_cast<double>(i) / static_cast<double>(fft_size)));
        win[static_cast<size_t>(i)] = static_cast<float>(w);
        win_sum += w;
    }
    const float inv_norm_sq = static_cast<float>(1.0 / (win_sum * win_sum));

    fftwf_complex* in_buf = fftwf_alloc_complex(static_cast<size_t>(fft_size));
    fftwf_complex* out_buf = fftwf_alloc_complex(static_cast<size_t>(fft_size));
    fftwf_plan plan = nullptr;
    {
        std::lock_guard<std::mutex> lk(fftw_plan_mutex());
        plan = fftwf_plan_dft_1d(fft_size, in_buf, out_buf, FFTW_FORWARD, FFTW_ESTIMATE);
    }

    std::vector<float> raw_f32(static_cast<size_t>(fft_size) * 2);
    std::vector<int16_t> raw_i16(static_cast<size_t>(fft_size) * 2);
    std::vector<float> mag_sq(static_cast<size_t>(fft_size));
    std::vector<double> avg_power(static_cast<size_t>(fft_size), 0.0);

    constexpr uint64_t kMaxOutPreviewSamples = 4ULL * 1024ULL * 1024ULL;
    const int max_rows = static_cast<int>(std::clamp<uint64_t>(
        kMaxOutPreviewSamples / static_cast<uint64_t>(fft_size), 1ULL, 32ULL));
    const int half = fft_size / 2;
    int rows_done = 0;

    for (int r = 0; r < max_rows; ++r) {
        if (format == OutputFormat::CF32) {
            if (std::fread(raw_f32.data(), sizeof(float) * 2, static_cast<size_t>(fft_size), fp) <
                static_cast<size_t>(fft_size)) {
                break;
            }
            for (int i = 0; i < fft_size; ++i) {
                const float w = win[static_cast<size_t>(i)];
                in_buf[i][0] = raw_f32[static_cast<size_t>(2 * i)] * w;
                in_buf[i][1] = raw_f32[static_cast<size_t>(2 * i + 1)] * w;
            }
        } else {
            if (std::fread(raw_i16.data(), sizeof(int16_t) * 2, static_cast<size_t>(fft_size), fp) <
                static_cast<size_t>(fft_size)) {
                break;
            }
            constexpr float kScale = 1.0f / 32768.0f;
            for (int i = 0; i < fft_size; ++i) {
                const float w = win[static_cast<size_t>(i)] * kScale;
                in_buf[i][0] = static_cast<float>(raw_i16[static_cast<size_t>(2 * i)]) * w;
                in_buf[i][1] = static_cast<float>(raw_i16[static_cast<size_t>(2 * i + 1)]) * w;
            }
        }

        fftwf_execute(plan);
        volk_32fc_magnitude_squared_32f(
            mag_sq.data(),
            reinterpret_cast<const lv_32fc_t*>(out_buf),
            static_cast<unsigned int>(fft_size));

        for (int i = 0; i < fft_size; ++i) {
            const int src_i = (i + half) % fft_size;
            avg_power[static_cast<size_t>(i)] += static_cast<double>(mag_sq[static_cast<size_t>(src_i)] * inv_norm_sq);
        }
        ++rows_done;
    }

    std::fclose(fp);
    {
        std::lock_guard<std::mutex> lk(fftw_plan_mutex());
        fftwf_destroy_plan(plan);
    }
    fftwf_free(in_buf);
    fftwf_free(out_buf);

    if (rows_done == 0) {
        err = "Output file has fewer samples than one FFT window.";
        return false;
    }

    std::vector<float> psd_full(static_cast<size_t>(fft_size));
    float min_db = 0.0f;
    float max_db = -200.0f;
    const double inv_rows = 1.0 / static_cast<double>(rows_done);
    for (int i = 0; i < fft_size; ++i) {
        const float p = static_cast<float>(avg_power[static_cast<size_t>(i)] * inv_rows);
        const float db = 10.0f * std::log10(std::max(p, 1e-16f));
        psd_full[static_cast<size_t>(i)] = db;
        if (db < min_db) min_db = db;
        if (db > max_db) max_db = db;
    }

    result.sample_rate = sample_rate;
    result.start_sec = 0.0;
    result.span_sec = (static_cast<double>(rows_done) * static_cast<double>(fft_size)) / sample_rate;
    result.fft_size = fft_size;
    result.psd_db = downsample_peak_hold(psd_full, out_psd_bins);
    result.psd_bins = static_cast<int>(result.psd_db.size());
    result.min_db = std::max(-140.0f, std::floor((min_db - 5.0f) / 5.0f) * 5.0f);
    result.max_db = std::min(5.0f, std::ceil((max_db + 5.0f) / 5.0f) * 5.0f);
    return true;
}

} // namespace sig_extract

#include "channelizer.hpp"
#include "chunk_reader.hpp"
#include "dsp_pipeline.hpp"
#include "output_writer.hpp"
#include "spectrum.hpp"

#include <fftw3.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace sig_extract;

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "[FAIL] " << __func__ << ":" << __LINE__ << " - " << (msg)   \
                      << "\n";                                                        \
            return false;                                                             \
        }                                                                             \
    } while (0)

// Write a contiguous byte buffer split across multiple chunk files with arbitrary (unaligned) sizes
bool write_split_chunks(
    const fs::path& dir,
    const std::vector<int16_t>& frames,
    const std::vector<size_t>& chunk_byte_sizes,
    std::vector<fs::path>& out_paths) {
    fs::create_directories(dir);
    const uint8_t* raw = reinterpret_cast<const uint8_t*>(frames.data());
    const size_t total_bytes = frames.size() * sizeof(int16_t);
    size_t offset = 0;
    size_t idx = 0;
    out_paths.clear();

    while (offset < total_bytes) {
        size_t sz = (idx < chunk_byte_sizes.size()) ? chunk_byte_sizes[idx] : (total_bytes - offset);
        sz = std::min(sz, total_bytes - offset);
        fs::path p = dir / ("chunk_" + std::to_string(idx + 1) + ".bin");
        std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw + offset), static_cast<std::streamsize>(sz));
        if (!ofs) return false;
        out_paths.push_back(p);
        offset += sz;
        ++idx;
    }
    return true;
}

// Compute peak frequency (Hz) and peak-to-second-highest-spur SNR (dB) on steady-state window
void analyze_tone_cf32(
    const std::vector<std::complex<float>>& sig,
    double fs,
    double& out_peak_hz,
    double& out_peak_db,
    double& out_sfdr_db) {
    const int N = 4096;
    const size_t start = (sig.size() > static_cast<size_t>(N) + 256) ? (sig.size() / 2 - N / 2) : 0;
    fftwf_complex* in = fftwf_alloc_complex(N);
    fftwf_complex* out = fftwf_alloc_complex(N);

    double win_sum = 0.0;
    for (int i = 0; i < N; ++i) {
        // Blackman-Harris window for >92 dB sidelobes so we can accurately measure SFDR
        const double x = kTwoPi * static_cast<double>(i) / static_cast<double>(N);
        const double w = 0.35875 - 0.48829 * std::cos(x) + 0.14128 * std::cos(2.0 * x) - 0.01168 * std::cos(3.0 * x);
        win_sum += w;
        const auto s = (start + i < sig.size()) ? sig[start + i] : std::complex<float>(0.0f, 0.0f);
        in[i][0] = static_cast<float>(s.real() * w);
        in[i][1] = static_cast<float>(s.imag() * w);
    }

    fftwf_plan plan = fftwf_plan_dft_1d(N, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    fftwf_execute(plan);
    fftwf_destroy_plan(plan);

    const double inv_norm = 1.0 / (win_sum * win_sum);
    std::vector<double> p_db(N);
    int peak_bin = 0;
    double peak_val = -300.0;

    for (int i = 0; i < N; ++i) {
        const int shifted = (i + N / 2) % N;
        const double re = out[shifted][0];
        const double im = out[shifted][1];
        const double p = (re * re + im * im) * inv_norm;
        p_db[i] = 10.0 * std::log10(std::max(p, 1e-18));
        if (p_db[i] > peak_val) {
            peak_val = p_db[i];
            peak_bin = i;
        }
    }

    // Parabolic interpolation around peak bin for sub-bin frequency estimate
    double delta = 0.0;
    if (peak_bin > 0 && peak_bin < N - 1) {
        const double y0 = p_db[peak_bin - 1];
        const double y1 = p_db[peak_bin];
        const double y2 = p_db[peak_bin + 1];
        const double denom = (y0 - 2.0 * y1 + y2);
        if (std::abs(denom) > 1e-12) {
            delta = 0.5 * (y0 - y2) / denom;
        }
    }
    const double bin_f = (static_cast<double>(peak_bin) + delta - 0.5 * N) * (fs / static_cast<double>(N));

    // Highest spur outside +-8 bins of the main lobe
    double max_spur = -200.0;
    for (int i = 0; i < N; ++i) {
        if (std::abs(i - peak_bin) <= 8) continue;
        if (p_db[i] > max_spur) max_spur = p_db[i];
    }

    fftwf_free(in);
    fftwf_free(out);

    out_peak_hz = bin_f;
    out_peak_db = peak_val;
    out_sfdr_db = peak_val - max_spur;
}

bool test_unaligned_chunks_and_seek(const fs::path& tmp_root) {
    std::cout << "Running test_unaligned_chunks_and_seek...\n";

    // Natural sort check
    CHECK(natural_less("chunk_2.bin", "chunk_10.bin"), "natural_less failed for chunk_2 vs chunk_10");
    CHECK(!natural_less("chunk_10.bin", "chunk_2.bin"), "natural_less anti-symmetry failed");

    const size_t num_frames = 50000;
    std::vector<int16_t> orig(num_frames * 6);
    for (size_t i = 0; i < num_frames; ++i) {
        for (int k = 0; k < 6; ++k) {
            orig[i * 6 + k] = static_cast<int16_t>(((i * 7 + k * 13) % 60000) - 30000);
        }
    }

    // Deliberately hostile chunk sizes: NOT multiples of 12 AND NOT multiples of 4 (including a 7-byte chunk!)
    const fs::path dir = tmp_root / "unaligned_chunks";
    std::vector<fs::path> created;
    CHECK(write_split_chunks(dir, orig, {100003, 99997, 7, 150005, 50001}, created), "Failed to write chunks");

    auto discovered = discover_chunks(dir, "*.bin");
    CHECK(discovered.size() == created.size(), "Chunk discovery count mismatch");

    ChunkStreamReader reader;
    std::string err;
    CHECK(reader.open(discovered, err), "Reader open failed: " + err);
    CHECK(reader.total_frames() == num_frames, "Total frames mismatch");
    CHECK(reader.unaligned_chunk_count() >= 4, "Expected unaligned chunks to be detected");

    // Read in odd block sizes to cross every chunk seam mid-frame
    std::vector<int16_t> readback(num_frames * 6, 0);
    size_t pos = 0;
    while (pos < num_frames) {
        size_t got = reader.read_frames(readback.data() + pos * 6, 777, err);
        CHECK(err.empty(), "Read error: " + err);
        CHECK(got > 0, "Unexpected early EOF");
        pos += got;
    }
    CHECK(readback == orig, "Stitched frame data did not match original bit-for-bit!");

    // Test seeking right across unaligned chunk seams
    for (uint64_t seek_f : {0ULL, 8333ULL, 16666ULL, 16667ULL, 29167ULL, 49999ULL}) {
        CHECK(reader.seek_frame(seek_f, err), "Seek failed: " + err);
        int16_t one[6] = {};
        size_t got = reader.read_frames(one, 1, err);
        CHECK(got == 1 && err.empty(), "Post-seek read failed");
        for (int k = 0; k < 6; ++k) {
            CHECK(one[k] == orig[seek_f * 6 + k], "Post-seek sample mismatch at frame " + std::to_string(seek_f));
        }
    }

    std::cout << "  [PASS] Unaligned chunk stitching & 64-bit seeking verified.\n";
    return true;
}

bool test_ddc_integer_and_fractional_extraction(const fs::path& tmp_root) {
    std::cout << "Running test_ddc_integer_and_fractional_extraction...\n";

    // Generate 25 ms of 3-channel 64 MSPS interleaved ci16 data (1,600,000 frames = 19.2 MB)
    // Split across 4 unaligned chunks!
    const double fs = 64e6;
    const size_t num_frames = 1600000; // 25 ms
    std::vector<int16_t> raw(num_frames * 6, 0);

    // Ch 0: strong interferer at +12.1 MHz
    // Ch 1:
    //   - Desired tone A at +12.25 MHz (amp 0.4) -> when offset=+12.0 MHz, lands at +250 kHz
    //   - Strong out-of-band blocker at +14.0 MHz (amp 0.4) -> must be rejected by >75 dB
    //   - Desired tone B at -7.20 MHz (amp 0.4) -> when offset=-7.5 MHz, lands at +300 kHz (for 2.4 MSPS test)
    // Ch 2: strong interferer at +12.25 MHz (same freq as Ch 1 to verify zero crosstalk)
    const double w_ch0 = kTwoPi * (12.1e6 / fs);
    const double w_a   = kTwoPi * (12.25e6 / fs);
    const double w_blk = kTwoPi * (14.0e6 / fs);
    const double w_b   = kTwoPi * (-7.20e6 / fs);

    for (size_t n = 0; n < num_frames; ++n) {
        const double dn = static_cast<double>(n);
        // Ch 0
        raw[n * 6 + 0] = static_cast<int16_t>(std::lrint(14000.0 * std::cos(w_ch0 * dn)));
        raw[n * 6 + 1] = static_cast<int16_t>(std::lrint(14000.0 * std::sin(w_ch0 * dn)));
        // Ch 1
        const double i1 = 10000.0 * std::cos(w_a * dn) + 10000.0 * std::cos(w_blk * dn) + 10000.0 * std::cos(w_b * dn);
        const double q1 = 10000.0 * std::sin(w_a * dn) + 10000.0 * std::sin(w_blk * dn) + 10000.0 * std::sin(w_b * dn);
        raw[n * 6 + 2] = static_cast<int16_t>(std::lrint(i1));
        raw[n * 6 + 3] = static_cast<int16_t>(std::lrint(q1));
        // Ch 2
        raw[n * 6 + 4] = static_cast<int16_t>(std::lrint(15000.0 * std::cos(w_a * dn)));
        raw[n * 6 + 5] = static_cast<int16_t>(std::lrint(15000.0 * std::sin(w_a * dn)));
    }

    const fs::path chunk_dir = tmp_root / "rf_chunks";
    std::vector<fs::path> chunks;
    // Unaligned chunk boundaries right in the middle of our extraction window!
    CHECK(write_split_chunks(chunk_dir, raw, {4500005, 4500007, 4500001}, chunks), "Failed to write RF chunks");

    // --- Case 1: Exact integer decimation (64 MSPS -> 1 MSPS), SigMF + cf32 ---
    {
        DspConfig cfg;
        cfg.input_sample_rate = fs;
        cfg.channel = 1;
        cfg.center_offset_hz = 12.0e6;
        cfg.output_sample_rate = 1.0e6;
        cfg.bandwidth_hz = 0.7e6;
        cfg.start_sec = 0.002;
        cfg.duration_sec = 0.015; // 15,000 samples

        OutputConfig out_cfg;
        out_cfg.output_path = tmp_root / "out_int_1m";
        out_cfg.format = OutputFormat::CF32;
        out_cfg.write_sigmf = true;
        out_cfg.rf_center_freq_hz = 1.5e9;

        OutputWriter writer;
        std::string err;
        CHECK(writer.open(out_cfg, cfg, err), "Writer open failed: " + err);
        ExtractProgress stats;
        CHECK(run_extraction(chunks, cfg, writer, nullptr, nullptr, stats, err), "Integer extraction failed: " + err);

        DspPipeline p;
        CHECK(p.init(cfg, err), err);
        CHECK(!p.plan().uses_fractional_resampler, "1 MHz from 64 MHz should bypass fractional resampler");
        CHECK(writer.finalize(p.plan(), chunks, err), "Finalize failed: " + err);
        CHECK(stats.out_samples_written == 15000, "Exact sample count mismatch for 1 MHz");
        CHECK(writer.data_path().filename().string() == "out_int_1m.cf32.sigmf-data",
              "Expected .cf32.sigmf-data suffix, got: " + writer.data_path().filename().string());
        CHECK(writer.meta_path().filename().string() == "out_int_1m.cf32.sigmf-meta",
              "Expected .cf32.sigmf-meta suffix, got: " + writer.meta_path().filename().string());
        CHECK(fs::exists(writer.data_path()) && fs::exists(writer.meta_path()), "SigMF files missing");

        // Read back cf32 and verify tone frequency & SFDR
        std::vector<std::complex<float>> out_sig(15000);
        std::ifstream ifs(writer.data_path(), std::ios::binary);
        ifs.read(reinterpret_cast<char*>(out_sig.data()), static_cast<std::streamsize>(out_sig.size() * sizeof(std::complex<float>)));
        CHECK(static_cast<bool>(ifs), "Failed reading output cf32");

        double peak_hz = 0, peak_db = 0, sfdr_db = 0;
        analyze_tone_cf32(out_sig, cfg.output_sample_rate, peak_hz, peak_db, sfdr_db);
        std::cout << "  [Case 1: 64M->1M int] peak=" << peak_hz << " Hz, level=" << peak_db
                  << " dBFS, SFDR=" << sfdr_db << " dB\n";
        CHECK(std::abs(peak_hz - 250000.0) < 100.0, "Integer DDC peak frequency mismatch");
        CHECK(sfdr_db > 75.0, "Integer decimation SFDR / blocker rejection too low");

        // Verify SigMF meta contains required fields
        std::ifstream mfs(writer.meta_path());
        std::string meta((std::istreambuf_iterator<char>(mfs)), std::istreambuf_iterator<char>());
        CHECK(meta.find("\"core:datatype\": \"cf32_le\"") != std::string::npos, "SigMF datatype missing");
        CHECK(meta.find("\"core:sample_rate\": 1000000") != std::string::npos, "SigMF sample_rate missing");
    }

    // --- Case 2: Fractional sample rate (64 MSPS -> 2.4 MSPS), ci16 output ---
    {
        DspConfig cfg;
        cfg.input_sample_rate = fs;
        cfg.channel = 1;
        cfg.center_offset_hz = -7.5e6;
        cfg.output_sample_rate = 2.4e6; // 64 / 2.4 = 26.6666...
        cfg.bandwidth_hz = 1.8e6;
        cfg.start_sec = 0.001;
        cfg.duration_sec = 0.015; // 36,000 samples

        OutputConfig out_cfg;
        // Intentionally pass wrong extension (.cf32) with CI16 format to verify automatic suffix correction
        out_cfg.output_path = tmp_root / "out_frac_2p4m.cf32";
        out_cfg.format = OutputFormat::CI16;
        out_cfg.write_sigmf = false;

        OutputWriter writer;
        std::string err;
        CHECK(writer.open(out_cfg, cfg, err), "Writer open failed: " + err);
        CHECK(writer.data_path().filename().string() == "out_frac_2p4m.ci16",
              "Expected automatic .ci16 suffix, got: " + writer.data_path().filename().string());
        ExtractProgress stats;
        CHECK(run_extraction(chunks, cfg, writer, nullptr, nullptr, stats, err), "Fractional 2.4M extraction failed: " + err);

        DspPipeline p;
        CHECK(p.init(cfg, err), err);
        CHECK(p.plan().uses_fractional_resampler, "2.4 MHz from 64 MHz must use fractional resampler");
        CHECK(writer.finalize(p.plan(), chunks, err), "Finalize failed: " + err);
        CHECK(stats.out_samples_written == 36000, "Exact sample count mismatch for 2.4 MHz");
        CHECK(stats.clipped_samples == 0, "Unexpected clipping in ci16 output");

        // Read back ci16 and convert to cf32 for spectral analysis
        std::vector<int16_t> out_i16(36000 * 2);
        std::ifstream ifs(writer.data_path(), std::ios::binary);
        ifs.read(reinterpret_cast<char*>(out_i16.data()), static_cast<std::streamsize>(out_i16.size() * sizeof(int16_t)));
        CHECK(static_cast<bool>(ifs), "Failed reading output ci16");

        std::vector<std::complex<float>> out_sig(36000);
        for (size_t i = 0; i < 36000; ++i) {
            out_sig[i] = std::complex<float>(out_i16[2 * i] / 32768.0f, out_i16[2 * i + 1] / 32768.0f);
        }

        double peak_hz = 0, peak_db = 0, sfdr_db = 0;
        analyze_tone_cf32(out_sig, cfg.output_sample_rate, peak_hz, peak_db, sfdr_db);
        std::cout << "  [Case 2: 64M->2.4M frac ci16] peak=" << peak_hz << " Hz, level=" << peak_db
                  << " dBFS, SFDR=" << sfdr_db << " dB\n";
        CHECK(std::abs(peak_hz - 300000.0) < 200.0, "Fractional 2.4M peak frequency mismatch");
        CHECK(sfdr_db > 70.0, "Fractional 2.4M SFDR too low");
    }

    // --- Case 3: High-ratio narrowband fractional rate (64 MSPS -> 48 kSPS) ---
    {
        // Note: 25 ms at 48 kSPS = 1200 samples; test pipeline directly with 48 kSPS
        DspConfig cfg;
        cfg.input_sample_rate = fs;
        cfg.channel = 1;
        cfg.center_offset_hz = 12.244e6; // Tone A at +12.25 MHz lands at +6.0 kHz!
        cfg.output_sample_rate = 48000.0; // Ratio = 1333.3333...
        cfg.bandwidth_hz = 36000.0;
        cfg.start_sec = 0.0;
        cfg.duration_sec = 0.020; // 960 samples

        OutputConfig out_cfg;
        out_cfg.output_path = tmp_root / "out_frac_48k.cf32";
        out_cfg.format = OutputFormat::CF32;

        OutputWriter writer;
        std::string err;
        CHECK(writer.open(out_cfg, cfg, err), err);
        ExtractProgress stats;
        CHECK(run_extraction(chunks, cfg, writer, nullptr, nullptr, stats, err), "48k extraction failed: " + err);
        DspPipeline p;
        CHECK(p.init(cfg, err), err);
        CHECK(writer.finalize(p.plan(), chunks, err), err);
        CHECK(stats.out_samples_written == 960, "Exact sample count mismatch for 48 kHz");

        // Verify frequency via 512-point DFT on steady-state samples [200..711]
        std::vector<std::complex<float>> out_sig(960);
        std::ifstream ifs(writer.data_path(), std::ios::binary);
        ifs.read(reinterpret_cast<char*>(out_sig.data()), static_cast<std::streamsize>(out_sig.size() * sizeof(std::complex<float>)));

        const int N = 512;
        fftwf_complex* in = fftwf_alloc_complex(N);
        fftwf_complex* out = fftwf_alloc_complex(N);
        for (int i = 0; i < N; ++i) {
            const double w = 0.5 * (1.0 - std::cos(kTwoPi * i / N));
            in[i][0] = static_cast<float>(out_sig[200 + i].real() * w);
            in[i][1] = static_cast<float>(out_sig[200 + i].imag() * w);
        }
        fftwf_plan plan = fftwf_plan_dft_1d(N, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
        fftwf_execute(plan);
        fftwf_destroy_plan(plan);
        int best = 0;
        double best_p = -1.0;
        for (int i = 0; i < N; ++i) {
            int s = (i + N / 2) % N;
            double p = out[s][0] * out[s][0] + out[s][1] * out[s][1];
            if (p > best_p) { best_p = p; best = i; }
        }
        fftwf_free(in);
        fftwf_free(out);
        double f_est = (best - N / 2) * (48000.0 / N);
        std::cout << "  [Case 3: 64M->48k frac] peak=" << f_est << " Hz (expected 6000 Hz)\n";
        CHECK(std::abs(f_est - 6000.0) < 200.0, "48 kHz narrowband fractional peak mismatch");
    }

    // --- Case 4: High-resolution Spectrum & Waterfall Analyzer (up to 1M FFT) on unaligned chunks ---
    {
        SpectrumResult sres;
        std::string err;
        CHECK(compute_chunk_spectrum(chunks, 1, fs, 0.002, 262144, 48, 16384, 1024, sres, err),
              "High-res 262144 FFT spectrum failed: " + err);
        CHECK(sres.fft_size == 262144 && sres.psd_bins == 16384 && sres.waterfall_bins == 1024,
              "High-res spectrum dimensions mismatch");
        int expected_bin = static_cast<int>(std::llround(((12.25 + 32.0) / 64.0) * 16384.0));
        float local_max = -200.0f;
        for (int b = expected_bin - 3; b <= expected_bin + 3; ++b) {
            local_max = std::max(local_max, sres.psd_db[static_cast<size_t>(b)]);
        }
        std::cout << "  [Case 4: 262k FFT Spectrum preview] +12.25 MHz peak=" << local_max
                  << " dBFS (rows=" << sres.waterfall_rows << ")\n";
        CHECK(local_max > -20.0f, "Expected strong tone peak in 262k FFT spectrum preview");

        // Also test 1M FFT (1,048,576 points) on the 1.6M-frame capture
        SpectrumResult sres_1m;
        CHECK(compute_chunk_spectrum(chunks, 1, fs, 0.0, 1048576, 48, 16384, 1024, sres_1m, err),
              "1M FFT spectrum failed: " + err);
        CHECK(sres_1m.fft_size == 1048576 && sres_1m.waterfall_rows == 1,
              "1M FFT dimensions mismatch");
        std::cout << "  [Case 4b: 1M FFT Spectrum preview] FFT=" << sres_1m.fft_size
                  << ", RBW=" << (fs / sres_1m.fft_size) << " Hz\n";
    }

    std::cout << "  [PASS] Integer, fractional, SigMF, ci16, and spectrum tests passed.\n";
    return true;
}

// Cross filter history boundaries with short, odd and parallel blocks.
bool test_parallel_pipeline() {
    DspConfig cfg;
    cfg.channel = 2;
    cfg.center_offset_hz = -3.125e6;
    cfg.output_sample_rate = 2.4e6;
    cfg.threads = 1;
    cfg.portable = true;
    DspPipeline reference, parallel;
    std::string err;
    CHECK(reference.init(cfg, err), err);
    cfg.threads = 3;
    cfg.portable = false;
    CHECK(parallel.init(cfg, err), err);
    std::vector<std::complex<float>> a, b;
    for (size_t frames : {1, 2, 27, 28, 29, 262143, 3, 131075, 7, 65539}) {
        std::vector<int16_t> raw(6 * frames);
        for (size_t i = 0; i < raw.size(); ++i)
            raw[i] = static_cast<int16_t>(static_cast<int>((i * 197 + frames) % 65536) - 32768);
        reference.process_interleaved(raw.data(), frames, a);
        parallel.process_interleaved(raw.data(), frames, b);
    }
    CHECK(!a.empty() && a.size() == b.size(), "Parallel output length");
    for (size_t i = 0; i < a.size(); ++i)
        CHECK(std::abs(a[i] - b[i]) < 1e-6f, "Parallel sample mismatch");
    return true;
}

bool test_channelizer(const fs::path& root) {
    constexpr int start = 6431, count = 1200;
    constexpr double offset = 275000;
    std::vector<int16_t> frames((start + count * 320 + 6000) * 6);
    for (size_t i = 0; i < frames.size()/6; ++i) {
        const double t = (static_cast<double>(i) - start) / 64e6;
        // A positive bin with residual modulation, plus a wrapped negative bin.
        auto x = std::polar(8192., kTwoPi * (offset + 625000) * t)
               + std::polar(4096., kTwoPi * (offset - 32000000) * t);
        frames[i*6+4] = std::lround(x.real());
        frames[i*6+5] = std::lround(x.imag());
    }
    std::vector<fs::path> paths;
    CHECK(write_split_chunks(root / "pfb_input", frames, {17777, 2012345}, paths), "Input");
    DspConfig cfg;
    cfg.channel = 2;
    cfg.center_offset_hz = offset;
    cfg.start_sec = start / 64e6;
    cfg.duration_sec = count / 200000.;
    cfg.gain_linear = 2;
    OutputConfig out;
    out.output_path = root / "bank";
    ExtractProgress stats;
    std::string err;
    CHECK(run_channelizer(paths, cfg, out, nullptr, {}, stats, err), err);
    CHECK(stats.out_samples_written == count && stats.percent == 100, "Progress");
    for (int k = 0; k < 320; ++k) {
        auto file = out.output_path / ("ch_" + std::to_string(k+1000).substr(1) + ".cf32");
        CHECK(fs::file_size(file) == count * 8, "Unexpected channel length");
        std::ifstream in(file, std::ios::binary);
        for (int n = 0; n < count; ++n) {
            std::complex<float> sample;
            in.read(reinterpret_cast<char*>(&sample), sizeof(sample));
            auto expected = k == 163 ? std::polar(0.5, kTwoPi*n/8)
                                     : std::complex<double>(k == 0 ? 0.25 : 0);
            CHECK(in && std::abs(std::complex<double>(sample)-expected) < 0.00015,
                  "Incorrect amplitude, phase or isolation in bin " + std::to_string(k));
        }
    }
    std::ifstream csv(out.output_path / "channels.csv");
    std::string line;
    for (int i = 0; i <= 320; ++i) CHECK(std::getline(csv, line), "Missing channel row");
    CHECK(line == "319,-31925000,-31925000,200000,ch_319.cf32", "Grid wrap");
    CHECK(!run_channelizer(paths, cfg, out, nullptr, {}, stats, err), "Existing folder");
    cfg.input_sample_rate = 32e6;
    PipelinePlan plan;
    CHECK(!plan_channelizer(cfg, plan, err), "Invalid input rate");
    return true;
}

} // namespace

int main() {
    fs::path tmp_root = fs::temp_directory_path() / "sig_extract_tests";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);

    bool ok = true;
    ok = ok && test_parallel_pipeline();
    ok = ok && test_channelizer(tmp_root);
    ok = ok && test_unaligned_chunks_and_seek(tmp_root);
    ok = ok && test_ddc_integer_and_fractional_extraction(tmp_root);

    fs::remove_all(tmp_root, ec);

    if (ok) {
        std::cout << "\nALL TESTS PASSED!\n";
        return 0;
    }
    std::cerr << "\nTESTS FAILED!\n";
    return 1;
}

#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "output_writer.hpp"

namespace sig_extract {

struct SpectrumResult {
    double sample_rate = 64e6;
    double start_sec = 0.0;
    double span_sec = 0.0;
    int channel = 0;
    int fft_size = 4096;
    int psd_bins = 1024;
    int waterfall_rows = 0;
    int waterfall_bins = 0;
    float min_db = -120.0f;
    float max_db = 0.0f;
    std::vector<float> psd_db;          // Peak-held or averaged PSD across [-fs/2, +fs/2]
    std::vector<uint8_t> waterfall_u8;  // Row-major [row * waterfall_bins + col], mapped [min_db, max_db] -> [0, 255]
};

// Compute fast PSD + waterfall slice directly from multi-chunk 3-ch interleaved ci16 files.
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
    std::string& err);

// Compute PSD preview of an extracted cf32 or ci16 output file for verification.
bool compute_output_spectrum(
    const std::filesystem::path& file_path,
    OutputFormat format,
    double sample_rate,
    int fft_size,
    int out_psd_bins,
    SpectrumResult& result,
    std::string& err);

} // namespace sig_extract

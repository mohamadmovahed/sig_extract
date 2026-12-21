#pragma once

#include <complex>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "dsp_pipeline.hpp"

namespace sig_extract {

enum class OutputFormat {
    CF32,
    CI16
};

struct OutputConfig {
    std::filesystem::path output_path;
    OutputFormat format = OutputFormat::CF32;
    bool write_sigmf = false;
    double rf_center_freq_hz = 0.0; // Optional RF tuner frequency for SigMF core:frequency
    std::string description;
    size_t buffer_bytes = 2 * 1024 * 1024;
};

// Parse format string: "cf32", "ci16", "sigmf-cf32", "sigmf-ci16" (also accepts underscores)
bool parse_output_format(const std::string& str, OutputFormat& fmt, bool& sigmf);
std::string format_name(OutputFormat fmt, bool sigmf);

class OutputWriter {
public:
    OutputWriter() = default;
    ~OutputWriter();

    OutputWriter(const OutputWriter&) = delete;
    OutputWriter& operator=(const OutputWriter&) = delete;

    bool open(const OutputConfig& out_cfg, const DspConfig& dsp_cfg, std::string& err);
    bool write(const std::complex<float>* samples, size_t count, std::string& err);
    bool finalize(const PipelinePlan& plan, const std::vector<std::filesystem::path>& source_chunks, std::string& err);
    void close();

    uint64_t samples_written() const { return samples_written_; }
    uint64_t clipped_samples() const { return clipped_samples_; }
    const std::filesystem::path& data_path() const { return data_path_; }
    const std::filesystem::path& meta_path() const { return meta_path_; }

private:
    OutputConfig out_cfg_;
    DspConfig dsp_cfg_;
    std::filesystem::path data_path_;
    std::filesystem::path meta_path_;
    std::FILE* fp_ = nullptr;
    std::vector<int16_t> i16_buf_;
    uint64_t samples_written_ = 0;
    uint64_t clipped_samples_ = 0;
};

} // namespace sig_extract

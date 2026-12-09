#include "output_writer.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace sig_extract {

namespace {

std::FILE* open_file_wb(const std::filesystem::path& p) {
#ifdef _WIN32
    return _wfopen(p.wstring().c_str(), L"wb");
#else
    return std::fopen(p.c_str(), "wb");
#endif
}

std::string json_escape_str(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string utc_iso8601_now() {
    auto now = std::chrono::system_clock::now();
    std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc{};
#ifdef _WIN32
    gmtime_s(&tm_utc, &tt);
#else
    gmtime_r(&tt, &tm_utc);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_utc);
    return std::string(buf);
}

bool ends_with_icase(const std::string& str, const std::string& suffix) {
    if (suffix.size() > str.size()) return false;
    const size_t off = str.size() - suffix.size();
    for (size_t i = 0; i < suffix.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(str[off + i])) !=
            std::tolower(static_cast<unsigned char>(suffix[i]))) {
            return false;
        }
    }
    return true;
}

std::string strip_known_suffixes(std::string p) {
    static const char* kSigmfSufs[] = {".sigmf-data", ".sigmf-meta", ".sigmf"};
    for (const char* suf : kSigmfSufs) {
        if (ends_with_icase(p, suf)) {
            p.resize(p.size() - std::strlen(suf));
            break;
        }
    }
    static const char* kSampleSufs[] = {".cf32", ".fc32", ".ci16", ".sc16", ".cs16"};
    for (const char* suf : kSampleSufs) {
        if (ends_with_icase(p, suf)) {
            p.resize(p.size() - std::strlen(suf));
            break;
        }
    }
    return p;
}

} // namespace

bool parse_output_format(const std::string& str, OutputFormat& fmt, bool& sigmf) {
    std::string s;
    s.reserve(str.size());
    for (unsigned char c : str) {
        s.push_back(static_cast<char>(std::tolower(c)));
    }
    if (s == "cf32" || s == "cf32_le" || s == "fc32") {
        fmt = OutputFormat::CF32;
        sigmf = false;
        return true;
    }
    if (s == "ci16" || s == "ci16_le" || s == "sc16" || s == "cs16") {
        fmt = OutputFormat::CI16;
        sigmf = false;
        return true;
    }
    if (s == "sigmf" || s == "sigmf-cf32" || s == "sigmf_cf32") {
        fmt = OutputFormat::CF32;
        sigmf = true;
        return true;
    }
    if (s == "sigmf-ci16" || s == "sigmf_ci16") {
        fmt = OutputFormat::CI16;
        sigmf = true;
        return true;
    }
    return false;
}

std::string format_name(OutputFormat fmt, bool sigmf) {
    if (sigmf) {
        return (fmt == OutputFormat::CF32) ? "sigmf-cf32" : "sigmf-ci16";
    }
    return (fmt == OutputFormat::CF32) ? "cf32" : "ci16";
}

OutputWriter::~OutputWriter() {
    close();
}

void OutputWriter::close() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
}

bool OutputWriter::open(const OutputConfig& out_cfg, const DspConfig& dsp_cfg, std::string& err) {
    close();
    out_cfg_ = out_cfg;
    dsp_cfg_ = dsp_cfg;
    samples_written_ = 0;
    clipped_samples_ = 0;

    if (out_cfg_.output_path.empty()) {
        err = "Output path is empty.";
        return false;
    }

    const std::string sample_ext = (out_cfg_.format == OutputFormat::CF32) ? ".cf32" : ".ci16";
    const std::string base = strip_known_suffixes(out_cfg_.output_path.string());

    if (out_cfg_.write_sigmf) {
        data_path_ = std::filesystem::path(base + sample_ext + ".sigmf-data");
        meta_path_ = std::filesystem::path(base + sample_ext + ".sigmf-meta");
    } else {
        data_path_ = std::filesystem::path(base + sample_ext);
        meta_path_.clear();
    }

    // Ensure parent directory exists
    std::error_code ec;
    if (data_path_.has_parent_path()) {
        std::filesystem::create_directories(data_path_.parent_path(), ec);
    }

    fp_ = open_file_wb(data_path_);
    if (!fp_) {
        err = "Failed to open output file for writing: " + data_path_.string();
        return false;
    }

    // Large write buffer (2 MB) for high-speed streaming
    std::setvbuf(fp_, nullptr, _IOFBF, 2 * 1024 * 1024);
    return true;
}

bool OutputWriter::write(const std::complex<float>* samples, size_t count, std::string& err) {
    if (count == 0) return true;
    if (!fp_) {
        err = "Output file is not open.";
        return false;
    }

    if (out_cfg_.format == OutputFormat::CF32) {
        const size_t written = std::fwrite(samples, sizeof(std::complex<float>), count, fp_);
        if (written != count) {
            err = "Write error on output file: " + data_path_.string();
            return false;
        }
    } else {
        i16_buf_.resize(count * 2);
        constexpr float kScale = 32767.0f;
        uint64_t clips = 0;
        for (size_t i = 0; i < count; ++i) {
            float re = samples[i].real() * kScale;
            float im = samples[i].imag() * kScale;
            if (re > 32767.0f) { re = 32767.0f; ++clips; }
            else if (re < -32768.0f) { re = -32768.0f; ++clips; }
            if (im > 32767.0f) { im = 32767.0f; ++clips; }
            else if (im < -32768.0f) { im = -32768.0f; ++clips; }
            i16_buf_[2 * i] = static_cast<int16_t>(std::lrintf(re));
            i16_buf_[2 * i + 1] = static_cast<int16_t>(std::lrintf(im));
        }
        clipped_samples_ += clips;
        const size_t written = std::fwrite(i16_buf_.data(), sizeof(int16_t) * 2, count, fp_);
        if (written != count) {
            err = "Write error on output file: " + data_path_.string();
            return false;
        }
    }

    samples_written_ += count;
    return true;
}

bool OutputWriter::finalize(
    const PipelinePlan& plan,
    const std::vector<std::filesystem::path>& source_chunks,
    std::string& err) {
    if (fp_) {
        if (std::fflush(fp_) != 0) {
            err = "Failed to flush output file: " + data_path_.string();
            close();
            return false;
        }
        close();
    }

    if (!out_cfg_.write_sigmf) {
        return true;
    }

    const std::string datatype = (out_cfg_.format == OutputFormat::CF32) ? "cf32_le" : "ci16_le";
    const double capture_freq = out_cfg_.rf_center_freq_hz + dsp_cfg_.center_offset_hz;

    std::ostringstream oss;
    oss << std::setprecision(12);
    oss << "{\n";
    oss << "  \"global\": {\n";
    oss << "    \"core:datatype\": \"" << datatype << "\",\n";
    oss << "    \"core:sample_rate\": " << dsp_cfg_.output_sample_rate << ",\n";
    oss << "    \"core:version\": \"1.0.0\",\n";
    oss << "    \"core:recorder\": \"sig_extract 1.0.0\",\n";
    oss << "    \"core:description\": \"" << json_escape_str(
               out_cfg_.description.empty()
                   ? ("Subband extracted from channel " + std::to_string(dsp_cfg_.channel) +
                      " (" + plan.summary + ")")
                   : out_cfg_.description)
        << "\",\n";
    oss << "    \"sig_extract:source_channel\": " << dsp_cfg_.channel << ",\n";
    oss << "    \"sig_extract:input_sample_rate\": " << dsp_cfg_.input_sample_rate << ",\n";
    oss << "    \"sig_extract:center_offset_hz\": " << dsp_cfg_.center_offset_hz << ",\n";
    oss << "    \"sig_extract:bandwidth_hz\": " << dsp_cfg_.bandwidth_hz << ",\n";
    oss << "    \"sig_extract:start_sec\": " << dsp_cfg_.start_sec << ",\n";
    oss << "    \"sig_extract:duration_sec\": " << dsp_cfg_.duration_sec << ",\n";
    oss << "    \"sig_extract:samples_written\": " << samples_written_ << ",\n";
    oss << "    \"sig_extract:clipped_samples\": " << clipped_samples_ << ",\n";
    oss << "    \"sig_extract:pipeline\": \"" << json_escape_str(plan.summary) << "\",\n";
    oss << "    \"sig_extract:source_chunk_count\": " << source_chunks.size() << "\n";
    oss << "  },\n";
    oss << "  \"captures\": [\n";
    oss << "    {\n";
    oss << "      \"core:sample_start\": 0,\n";
    oss << "      \"core:frequency\": " << capture_freq << ",\n";
    oss << "      \"core:datetime\": \"" << utc_iso8601_now() << "\"\n";
    oss << "    }\n";
    oss << "  ],\n";
    oss << "  \"annotations\": []\n";
    oss << "}\n";

    std::ofstream ofs(meta_path_, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        err = "Failed to write SigMF metadata file: " + meta_path_.string();
        return false;
    }
    const std::string meta_str = oss.str();
    ofs.write(meta_str.data(), static_cast<std::streamsize>(meta_str.size()));
    if (!ofs) {
        err = "Error writing SigMF metadata file: " + meta_path_.string();
        return false;
    }
    return true;
}

} // namespace sig_extract

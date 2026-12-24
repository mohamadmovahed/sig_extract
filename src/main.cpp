#include "channelizer.hpp"
#include "chunk_reader.hpp"
#include "dsp_pipeline.hpp"
#include "output_writer.hpp"
#include "web_server.hpp"

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

std::atomic<bool> g_cli_cancel{false};

void cli_sig_handler(int) {
    g_cli_cancel.store(true);
}

// Parse a frequency string supporting optional suffixes: Hz, kHz/k, MHz/M, GHz/G
bool parse_freq_hz(const std::string& s, double& out_hz) {
    if (s.empty()) return false;
    char* endp = nullptr;
    double val = std::strtod(s.c_str(), &endp);
    if (endp == s.c_str()) return false;
    std::string suf(endp);
    for (char& c : suf) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (suf.empty() || suf == "hz") { out_hz = val; return true; }
    if (suf == "k" || suf == "khz") { out_hz = val * 1e3; return true; }
    if (suf == "m" || suf == "mhz") { out_hz = val * 1e6; return true; }
    if (suf == "g" || suf == "ghz") { out_hz = val * 1e9; return true; }
    return false;
}

void print_usage(const char* argv0) {
    std::cout
        << "sig_extract 1.0.0 - 3-Channel 64 MSPS Interleaved ci16 Subband Extractor\n\n"
        << "Usage:\n"
        << "  Web UI mode:\n"
        << "    " << argv0 << " --ui [--host 0.0.0.0] [--port 8080] [--input <default_dir>]\n\n"
        << "  CLI inspect mode:\n"
        << "    " << argv0 << " --inspect --input <dir_or_file> [--pattern <glob>] [--fs 64M]\n\n"
        << "  CLI extract mode:\n"
        << "    " << argv0 << " --input <dir_or_file> --channel <0|1|2> --offset <freq>\n"
        << "        --rate <out_fs> --duration <sec> --output <path> [options]\n\n"
        << "Options:\n"
        << "  --ui                    Launch embedded Web UI server\n"
        << "  --host <addr>           Web UI bind address (default: 0.0.0.0)\n"
        << "  --port <port>           Web UI HTTP port (default: 8080)\n"
        << "  --input, -i <path>      Chunk directory or single file\n"
        << "  --files <f1> <f2> ...   Explicit ordered list of chunk files\n"
        << "  --pattern <glob>        Filename wildcard filter when --input is a directory (e.g. \"*.bin\")\n"
        << "  --channelize            Split 64 MSPS into 320 x 200 kHz. --output is a new directory.\n"
        << "  --inspect               Show detected chunks, sizes, alignment, and total duration\n"
        << "  --fs <freq>             Per-channel input sample rate (default: 64M)\n"
        << "  --channel, -c <0|1|2>   Channel index to extract (default: 0)\n"
        << "  --offset, -f <freq>     Subband center frequency offset from channel center (e.g. 12.5M, -4.2M)\n"
        << "  --rate, -r <freq>       Output sample rate (integer or fractional, e.g. 2.4M, 48k, 1M)\n"
        << "  --bw, -b <freq>         Subband passband bandwidth (default: 0.8 * output rate)\n"
        << "  --start, -s <sec>       Start time offset in seconds (default: 0)\n"
        << "  --duration, -d <sec>    Duration to extract in seconds (required in extract mode)\n"
        << "  --format <fmt>          Output format: cf32, ci16, sigmf-cf32, sigmf-ci16 (default: cf32)\n"
        << "  --sigmf                 Also emit SigMF (.sigmf-data + .sigmf-meta)\n"
        << "  --threads auto|1..32     Single-subband DSP worker limit\n"
        << "  --portable              Disable custom AVX2 kernels\n"
        << "  --gain-db <dB>          Output gain in dB (default: 0)\n"
        << "  --rf-freq <freq>        Optional RF tuner center frequency for SigMF metadata (default: 0)\n"
        << "  --output, -o <path>     Output file path (or base path when --sigmf is enabled)\n"
        << "  --help, -h              Show this help message\n";
}

} // namespace

int main(int argc, char** argv) {
    using namespace sig_extract;

    // Default to launching Web UI if started with no arguments (e.g., double-clicked on Windows)
    if (argc <= 1) {
        WebServerOptions opts;
        return run_web_server(opts);
    }

    bool ui_mode = false;
    bool inspect_mode = false;
    WebServerOptions web_opts;
    std::string input_path;
    std::string pattern;
    std::vector<std::filesystem::path> explicit_files;

    DspConfig dsp_cfg;
    OutputConfig out_cfg;
    std::string fmt_str = "cf32";
    bool force_sigmf = false;
    double gain_db = 0.0;
    bool channelize = false;
    bool has_rate = false;
    bool has_duration = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                std::exit(1);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--ui") {
            ui_mode = true;
        } else if (arg == "--host") {
            web_opts.host = need_val(arg);
        } else if (arg == "--port") {
            web_opts.port = static_cast<uint16_t>(std::stoi(need_val(arg)));
        } else if (arg == "--channelize") {
            channelize = true;
        } else if (arg == "--inspect") {
            inspect_mode = true;
        } else if (arg == "--input" || arg == "-i") {
            input_path = need_val(arg);
        } else if (arg == "--pattern") {
            pattern = need_val(arg);
        } else if (arg == "--files") {
            while (i + 1 < argc && argv[i + 1][0] != '-') {
                explicit_files.emplace_back(argv[++i]);
            }
        } else if (arg == "--fs") {
            if (!parse_freq_hz(need_val(arg), dsp_cfg.input_sample_rate)) {
                std::cerr << "Invalid --fs value.\n";
                return 1;
            }
        } else if (arg == "--channel" || arg == "-c") {
            dsp_cfg.channel = std::stoi(need_val(arg));
        } else if (arg == "--offset" || arg == "-f") {
            if (!parse_freq_hz(need_val(arg), dsp_cfg.center_offset_hz)) {
                std::cerr << "Invalid --offset value.\n";
                return 1;
            }
        } else if (arg == "--rate" || arg == "-r") {
            if (!parse_freq_hz(need_val(arg), dsp_cfg.output_sample_rate)) {
                std::cerr << "Invalid --rate value.\n";
                return 1;
            }
            has_rate = true;
        } else if (arg == "--bw" || arg == "-b") {
            if (!parse_freq_hz(need_val(arg), dsp_cfg.bandwidth_hz)) {
                std::cerr << "Invalid --bw value.\n";
                return 1;
            }
        } else if (arg == "--start" || arg == "-s") {
            dsp_cfg.start_sec = std::stod(need_val(arg));
        } else if (arg == "--duration" || arg == "-d") {
            dsp_cfg.duration_sec = std::stod(need_val(arg));
            has_duration = true;
        } else if (arg == "--format") {
            fmt_str = need_val(arg);
        } else if (arg == "--sigmf") {
            force_sigmf = true;
        } else if (arg == "--threads") {
            const std::string value = need_val(arg);
            if (value == "auto") dsp_cfg.threads = 0;
            else if (!value.empty() && value.size() <= 2 &&
                     value.find_first_not_of("0123456789") == std::string::npos &&
                     std::stoi(value) >= 1 && std::stoi(value) <= 32)
                dsp_cfg.threads = std::stoi(value);
            else {
                std::cerr << "Use --threads auto or 1 through 32.\n";
                return 1;
            }
        } else if (arg == "--portable") {
            dsp_cfg.portable = true;
        } else if (arg == "--gain-db") {
            gain_db = std::stod(need_val(arg));
        } else if (arg == "--rf-freq") {
            if (!parse_freq_hz(need_val(arg), out_cfg.rf_center_freq_hz)) {
                std::cerr << "Invalid --rf-freq value.\n";
                return 1;
            }
        } else if (arg == "--output" || arg == "-o") {
            out_cfg.output_path = std::filesystem::path(need_val(arg));
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 1;
        }
    }

    if (ui_mode) {
        web_opts.default_input_dir = input_path;
        return run_web_server(web_opts);
    }

    std::vector<std::filesystem::path> chunks = explicit_files;
    if (chunks.empty() && !input_path.empty()) {
        chunks = discover_chunks(std::filesystem::path(input_path), pattern);
    }
    if (chunks.empty()) {
        std::cerr << "Error: no input chunk files found. Use --input <dir_or_file> or --files ...\n";
        return 1;
    }

    if (inspect_mode) {
        ChunkStreamReader reader;
        std::string err;
        if (!reader.open(chunks, err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        const double total_sec = static_cast<double>(reader.total_frames()) / dsp_cfg.input_sample_rate;
        std::cout << "Detected " << reader.chunks().size() << " chunk(s):\n";
        for (size_t i = 0; i < reader.chunks().size(); ++i) {
            const auto& c = reader.chunks()[i];
            std::cout << "  [" << i << "] " << c.path.filename().string()
                      << "  (" << c.size_bytes << " bytes"
                      << ((c.size_bytes % kBytesPerFrame != 0) ? ", non-multiple of 12B - stitched" : "")
                      << ")\n";
        }
        std::cout << std::fixed << std::setprecision(6)
                  << "Total bytes:    " << reader.total_bytes() << " ("
                  << std::setprecision(2) << (static_cast<double>(reader.total_bytes()) / (1024.0 * 1024.0 * 1024.0))
                  << " GiB)\n"
                  << "Total frames:   " << reader.total_frames() << "\n"
                  << "Total duration: " << std::setprecision(6) << total_sec
                  << " s @ " << (dsp_cfg.input_sample_rate / 1e6) << " MSPS\n";
        return 0;
    }

    if ((!channelize && !has_rate) || !has_duration || out_cfg.output_path.empty()) {
        std::cerr << "Error: CLI extraction requires --rate or --channelize, --duration, and --output.\n";
        print_usage(argv[0]);
        return 1;
    }

    if (!parse_output_format(fmt_str, out_cfg.format, out_cfg.write_sigmf)) {
        std::cerr << "Error: unknown --format '" << fmt_str << "' (use cf32, ci16, sigmf-cf32, sigmf-ci16).\n";
        return 1;
    }
    if (force_sigmf) out_cfg.write_sigmf = true;
    dsp_cfg.gain_linear = static_cast<float>(std::pow(10.0, gain_db / 20.0));
    if (channelize) {
        if (has_rate || dsp_cfg.bandwidth_hz != 0) {
            std::cerr << "Channelizer spacing and rate are fixed. Omit --rate and --bw.\n";
            return 1;
        }
        std::signal(SIGINT, cli_sig_handler);
        std::signal(SIGTERM, cli_sig_handler);
        ExtractProgress stats;
        std::string error;
        if (!run_channelizer(chunks, dsp_cfg, out_cfg, &g_cli_cancel,
                [](const ExtractProgress& p) {
                    std::cout << "\rChannelizing " << std::fixed << std::setprecision(1)
                              << p.percent << "%  " << p.throughput_mb_s << " MB/s" << std::flush;
                }, stats, error)) {
            std::cerr << "\n" << error << "\n";
            return 1;
        }
        std::cout << "\n320 channels, " << stats.out_samples_written << " samples each, "
                  << stats.clipped_samples << " clipped components. Map: "
                  << (out_cfg.output_path / "channels.csv") << "\n";
        return 0;
    }


    DspPipeline plan_check;
    std::string err;
    if (!plan_check.init(dsp_cfg, err)) {
        std::cerr << "Configuration error: " << err << "\n";
        return 1;
    }

    std::cout << "Chunks:   " << chunks.size() << "\n"
              << "Channel:  " << dsp_cfg.channel << "\n"
              << "Offset:   " << std::fixed << std::setprecision(6) << (dsp_cfg.center_offset_hz / 1e6) << " MHz\n"
              << "Pipeline: " << plan_check.plan().summary << "\n"
              << "Window:   start=" << dsp_cfg.start_sec << "s, duration=" << dsp_cfg.duration_sec
              << "s (" << plan_check.plan().target_out_samples << " output samples)\n"
              << "Format:   " << format_name(out_cfg.format, out_cfg.write_sigmf) << "\n";

    OutputWriter writer;
    if (!writer.open(out_cfg, dsp_cfg, err)) {
        std::cerr << "Output error: " << err << "\n";
        return 1;
    }

    std::signal(SIGINT, cli_sig_handler);
    std::signal(SIGTERM, cli_sig_handler);

    ExtractProgress final_stats;
    bool ok = run_extraction(
        chunks,
        dsp_cfg,
        writer,
        &g_cli_cancel,
        [](const ExtractProgress& p) {
            std::cout << "\rProgress: " << std::fixed << std::setprecision(1) << p.percent << "%  |  "
                      << p.throughput_mb_s << " MB/s  |  ETA " << p.eta_sec << "s      " << std::flush;
        },
        final_stats,
        err);

    std::cout << "\n";
    if (!ok) {
        writer.close();
        std::cerr << "Extraction failed: " << err << "\n";
        return 1;
    }

    if (!writer.finalize(plan_check.plan(), chunks, err)) {
        std::cerr << "Finalize error: " << err << "\n";
        return 1;
    }

    std::cout << std::fixed << std::setprecision(2)
              << "Done in " << final_stats.elapsed_sec << " s ("
              << final_stats.throughput_mb_s << " MB/s avg).\n"
              << "Samples written: " << final_stats.out_samples_written << "\n"
              << "Output data:     " << writer.data_path().string() << "\n";
    if (!writer.meta_path().empty()) {
        std::cout << "Output SigMF:    " << writer.meta_path().string() << "\n";
    }
    if (final_stats.clipped_samples > 0) {
        std::cout << "Warning: " << final_stats.clipped_samples
                  << " component samples clipped during ci16 conversion (consider lowering --gain-db).\n";
    }
    return 0;
}

#include "channelizer.hpp"
#include "web_server.hpp"

#include "chunk_reader.hpp"
#include "dsp_pipeline.hpp"
#include "json_util.hpp"
#include "output_writer.hpp"
#include "spectrum.hpp"
#include "web_ui_assets.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
using SocketType = SOCKET;
constexpr SocketType kInvalidSocket = INVALID_SOCKET;
inline void close_socket(SocketType s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using SocketType = int;
constexpr SocketType kInvalidSocket = -1;
inline void close_socket(SocketType s) { ::close(s); }
#endif

namespace sig_extract {

namespace {

std::atomic<bool> g_shutdown{false};

void signal_handler(int) {
    g_shutdown.store(true);
}

std::string url_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            unsigned int hex = 0;
            if (std::sscanf(in.substr(i + 1, 2).c_str(), "%x", &hex) == 1) {
                out.push_back(static_cast<char>(hex));
                i += 2;
                continue;
            }
        } else if (in[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(in[i]);
    }
    return out;
}

std::string get_query_param(const std::string& query, const std::string& key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string pair = (amp == std::string::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string::npos && pair.substr(0, eq) == key) {
            return url_decode(pair.substr(eq + 1));
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::string body;
};

struct HttpResponse {
    int status = 200;
    std::string content_type = "application/json; charset=utf-8";
    std::string body;
};

bool send_all(SocketType sock, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = ::send(sock, data + sent, static_cast<int>(std::min<size_t>(len - sent, 65536)), 0);
#else
        ssize_t n = ::send(sock, data + sent, len - sent, MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool read_http_request(SocketType sock, HttpRequest& req) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;

    while (header_end == std::string::npos) {
#ifdef _WIN32
        int n = ::recv(sock, buf, sizeof(buf), 0);
#else
        ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 1024 * 1024) return false;
    }

    const std::string header_part = raw.substr(0, header_end);
    size_t first_line_end = header_part.find("\r\n");
    std::string req_line = (first_line_end == std::string::npos)
                               ? header_part
                               : header_part.substr(0, first_line_end);

    std::istringstream iss(req_line);
    std::string target;
    iss >> req.method >> target;
    if (req.method.empty() || target.empty()) return false;

    size_t qpos = target.find('?');
    if (qpos != std::string::npos) {
        req.path = target.substr(0, qpos);
        req.query = target.substr(qpos + 1);
    } else {
        req.path = target;
    }

    // Parse Content-Length (case-insensitive)
    size_t content_len = 0;
    std::istringstream hss(header_part);
    std::string line;
    std::getline(hss, line); // skip request line
    while (std::getline(hss, line)) {
        std::string lower;
        lower.reserve(line.size());
        for (unsigned char c : line) lower.push_back(static_cast<char>(std::tolower(c)));
        if (lower.rfind("content-length:", 0) == 0) {
            content_len = static_cast<size_t>(std::strtoull(line.c_str() + 15, nullptr, 10));
        }
    }

    if (content_len > 16 * 1024 * 1024) return false;

    const size_t body_start = header_end + 4;
    req.body = raw.substr(body_start);
    while (req.body.size() < content_len) {
#ifdef _WIN32
        int n = ::recv(sock, buf, sizeof(buf), 0);
#else
        ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
#endif
        if (n <= 0) break;
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > content_len) {
        req.body.resize(content_len);
    }
    return true;
}

void write_http_response(SocketType sock, const HttpResponse& res) {
    const char* status_text = "OK";
    if (res.status == 400) status_text = "Bad Request";
    else if (res.status == 404) status_text = "Not Found";
    else if (res.status == 409) status_text = "Conflict";
    else if (res.status == 500) status_text = "Internal Server Error";

    std::ostringstream oss;
    oss << "HTTP/1.1 " << res.status << " " << status_text << "\r\n"
        << "Content-Type: " << res.content_type << "\r\n"
        << "Content-Length: " << res.body.size() << "\r\n"
        << "Cache-Control: no-store\r\n"
        << "Connection: close\r\n\r\n";
    const std::string hdr = oss.str();
    send_all(sock, hdr.data(), hdr.size());
    if (!res.body.empty()) {
        send_all(sock, res.body.data(), res.body.size());
    }
}

HttpResponse json_error(int status, const std::string& msg) {
    return HttpResponse{
        status,
        "application/json; charset=utf-8",
        std::string("{\"ok\":false,\"error\":\"") + json_escape(msg) + "\"}"
    };
}

// Job manager for asynchronous extraction with live progress & cancel
struct JobState {
    std::mutex mtx;
    bool running = false;
    bool done = false;
    bool ok = false;
    uint64_t job_id = 0;
    std::string error;
    std::string pipeline_summary;
    bool channelize = false;
    std::string data_path;
    std::string meta_path;
    std::string output_format_str;
    double output_sample_rate = 0.0;
    OutputFormat output_format = OutputFormat::CF32;
    ExtractProgress progress;
    std::atomic<bool> cancel_flag{false};
    std::thread worker;
};

JobState g_job;
std::string g_default_input_dir;

std::vector<std::filesystem::path> resolve_input_chunks(const JsonObject& obj) {
    auto it = obj.string_arrays.find("files");
    if (it != obj.string_arrays.end() && !it->second.empty()) {
        std::vector<std::filesystem::path> res;
        for (const auto& f : it->second) {
            if (!f.empty()) res.emplace_back(f);
        }
        return res;
    }
    const std::string input_path = obj.get_string("input_path");
    const std::string pattern = obj.get_string("pattern");
    return discover_chunks(std::filesystem::path(input_path), pattern);
}

HttpResponse handle_browse(const std::string& req_path) {
    namespace fs = std::filesystem;
    std::ostringstream oss;
    oss << "{\"ok\":true,";

#ifdef _WIN32
    if (req_path.empty()) {
        // List available Windows drive letters
        oss << "\"path\":\"\",\"parent\":\"\",\"entries\":[";
        DWORD mask = GetLogicalDrives();
        bool first = true;
        for (int i = 0; i < 26; ++i) {
            if (mask & (1u << i)) {
                char drv[4] = {static_cast<char>('A' + i), ':', '\\', '\0'};
                if (!first) oss << ",";
                first = false;
                oss << "{\"name\":\"" << drv << "\",\"path\":\"" << json_escape(drv)
                    << "\",\"is_dir\":true,\"size\":0}";
            }
        }
        oss << "]}";
        return HttpResponse{200, "application/json; charset=utf-8", oss.str()};
    }
#endif

    fs::path p = req_path.empty() ? fs::path("/") : fs::path(req_path);
    std::error_code ec;
    if (!fs::exists(p, ec) || !fs::is_directory(p, ec)) {
        return json_error(400, "Directory does not exist: " + p.string());
    }

    fs::path parent = p.has_parent_path() ? p.parent_path() : fs::path();
#ifdef _WIN32
    if (parent == p) {
        parent = fs::path(); // Allow going up from C:\ to drive list
    }
#endif

    struct Entry {
        std::string name;
        std::string full;
        bool is_dir;
        uint64_t size;
    };
    std::vector<Entry> dirs, files;

    for (const auto& e : fs::directory_iterator(p, fs::directory_options::skip_permission_denied, ec)) {
        std::error_code eec;
        bool is_d = e.is_directory(eec);
        bool is_f = !is_d && e.is_regular_file(eec);
        if (!is_d && !is_f) continue;
        Entry item;
        item.name = e.path().filename().string();
        item.full = e.path().string();
        item.is_dir = is_d;
        item.size = is_f ? e.file_size(eec) : 0;
        if (is_d) dirs.push_back(std::move(item));
        else files.push_back(std::move(item));
    }

    auto cmp = [](const Entry& a, const Entry& b) { return natural_less(a.name, b.name); };
    std::sort(dirs.begin(), dirs.end(), cmp);
    std::sort(files.begin(), files.end(), cmp);

    oss << "\"path\":\"" << json_escape(p.string()) << "\","
        << "\"parent\":\"" << json_escape(parent.string()) << "\","
        << "\"entries\":[";
    bool first = true;
    auto emit = [&](const Entry& e) {
        if (!first) oss << ",";
        first = false;
        oss << "{\"name\":\"" << json_escape(e.name)
            << "\",\"path\":\"" << json_escape(e.full)
            << "\",\"is_dir\":" << (e.is_dir ? "true" : "false")
            << ",\"size\":" << e.size << "}";
    };
    for (const auto& d : dirs) emit(d);
    for (const auto& f : files) emit(f);
    oss << "]}";
    return HttpResponse{200, "application/json; charset=utf-8", oss.str()};
}

HttpResponse handle_inspect(const std::string& body) {
    JsonObject obj;
    if (!parse_json_object(body, obj)) {
        return json_error(400, "Invalid JSON payload.");
    }
    const double fs = obj.get_number("input_sample_rate", 64e6);
    if (fs <= 0.0) return json_error(400, "Invalid input_sample_rate.");

    auto paths = resolve_input_chunks(obj);
    if (paths.empty()) {
        return json_error(400, "No chunk files found at the specified path.");
    }

    ChunkStreamReader reader;
    std::string err;
    if (!reader.open(paths, err)) {
        return json_error(400, err);
    }

    const double total_sec = static_cast<double>(reader.total_frames()) / fs;
    std::ostringstream oss;
    oss << std::setprecision(10);
    oss << "{\"ok\":true,"
        << "\"chunk_count\":" << reader.chunks().size() << ","
        << "\"total_bytes\":" << reader.total_bytes() << ","
        << "\"total_frames\":" << reader.total_frames() << ","
        << "\"total_duration_sec\":" << total_sec << ","
        << "\"unaligned_chunks\":" << reader.unaligned_chunk_count() << ","
        << "\"input_sample_rate\":" << fs << ","
        << "\"chunks\":[";
    for (size_t i = 0; i < reader.chunks().size(); ++i) {
        if (i > 0) oss << ",";
        const auto& c = reader.chunks()[i];
        oss << "{\"name\":\"" << json_escape(c.path.filename().string())
            << "\",\"path\":\"" << json_escape(c.path.string())
            << "\",\"size_bytes\":" << c.size_bytes
            << ",\"aligned_12\":" << ((c.size_bytes % kBytesPerFrame == 0) ? "true" : "false")
            << "}";
    }
    oss << "]}";
    return HttpResponse{200, "application/json; charset=utf-8", oss.str()};
}

HttpResponse handle_spectrum(const std::string& body) {
    JsonObject obj;
    if (!parse_json_object(body, obj)) {
        return json_error(400, "Invalid JSON payload.");
    }

    auto paths = resolve_input_chunks(obj);
    if (paths.empty()) {
        return json_error(400, "No chunk files found.");
    }

    const int ch = obj.get_int("channel", 0);
    const double fs = obj.get_number("input_sample_rate", 64e6);
    const double start_sec = obj.get_number("start_sec", 0.0);
    const int fft_size = obj.get_int("fft_size", 4096);
    const int num_rows = obj.get_int("num_rows", 48);
    const int psd_bins = obj.get_int("psd_bins", std::min(fft_size, 16384));
    const int wf_bins = obj.get_int("wf_bins", std::min(fft_size, 1024));

    SpectrumResult res;
    std::string err;
    if (!compute_chunk_spectrum(paths, ch, fs, start_sec, fft_size, num_rows, psd_bins, wf_bins, res, err)) {
        return json_error(400, err);
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "{\"ok\":true,"
        << "\"sample_rate\":" << std::setprecision(6) << res.sample_rate << ","
        << "\"start_sec\":" << res.start_sec << ","
        << "\"span_sec\":" << res.span_sec << ","
        << "\"channel\":" << res.channel << ","
        << "\"fft_size\":" << res.fft_size << ","
        << "\"psd_bins\":" << res.psd_bins << ","
        << "\"waterfall_rows\":" << res.waterfall_rows << ","
        << "\"waterfall_bins\":" << res.waterfall_bins << ","
        << "\"min_db\":" << std::setprecision(2) << res.min_db << ","
        << "\"max_db\":" << res.max_db << ","
        << "\"psd_db\":[";
    for (size_t i = 0; i < res.psd_db.size(); ++i) {
        if (i > 0) oss << ",";
        oss << res.psd_db[i];
    }
    oss << "],\"waterfall_b64\":\""
        << base64_encode(res.waterfall_u8.data(), res.waterfall_u8.size())
        << "\"}";

    return HttpResponse{200, "application/json; charset=utf-8", oss.str()};
}

HttpResponse handle_extract(const std::string& body) {
    JsonObject obj;
    if (!parse_json_object(body, obj)) {
        return json_error(400, "Invalid JSON payload.");
    }

    auto paths = resolve_input_chunks(obj);
    if (paths.empty()) {
        return json_error(400, "No input chunk files found.");
    }

    DspConfig dsp_cfg;
    dsp_cfg.input_sample_rate = obj.get_number("input_sample_rate", 64e6);
    dsp_cfg.channel = obj.get_int("channel", 0);
    dsp_cfg.center_offset_hz = obj.get_number("center_offset_hz", 0.0);
    dsp_cfg.output_sample_rate = obj.get_number("output_sample_rate", 1e6);
    dsp_cfg.bandwidth_hz = obj.get_number("bandwidth_hz", 0.0);
    dsp_cfg.start_sec = obj.get_number("start_sec", 0.0);
    dsp_cfg.duration_sec = obj.get_number("duration_sec", 1.0);
    dsp_cfg.threads = obj.get_int("threads", 0);
    dsp_cfg.portable = obj.get_bool("portable");
    const double gain_db = obj.get_number("gain_db", 0.0);
    dsp_cfg.gain_linear = static_cast<float>(std::pow(10.0, gain_db / 20.0));

    OutputConfig out_cfg;
    out_cfg.output_path = std::filesystem::path(obj.get_string("output_path"));
    if (out_cfg.output_path.empty()) {
        return json_error(400, "Output path is required.");
    }
    const std::string fmt_str = obj.get_string("format", "cf32");
    if (!parse_output_format(fmt_str, out_cfg.format, out_cfg.write_sigmf)) {
        return json_error(400, "Unsupported format: " + fmt_str);
    }
    out_cfg.rf_center_freq_hz = obj.get_number("rf_center_freq_hz", 0.0);
    out_cfg.description = obj.get_string("description", "");

    // Validate DSP plan upfront before starting background thread
    DspPipeline test_pipe;
    std::string err;
    const bool channelize = obj.get_bool("channelize");
    PipelinePlan plan;
    if (channelize) {
        if (!plan_channelizer(dsp_cfg, plan, err)) return json_error(400, err);
        dsp_cfg.output_sample_rate = 200000;
    } else if (!test_pipe.init(dsp_cfg, err)) {
        return json_error(400, err);
    }
    if (!channelize) plan = test_pipe.plan();

    {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (g_job.running) {
            return json_error(409, "An extraction job is already running. Cancel it or wait for completion.");
        }
        if (g_job.worker.joinable()) {
            g_job.worker.join();
        }
        g_job.running = true;
        g_job.done = false;
        g_job.ok = false;
        g_job.job_id++;
        g_job.error.clear();
        g_job.pipeline_summary = plan.summary;
        g_job.channelize = channelize;
        g_job.data_path.clear();
        g_job.meta_path.clear();
        g_job.output_format = out_cfg.format;
        g_job.output_format_str = format_name(out_cfg.format, out_cfg.write_sigmf);
        g_job.output_sample_rate = dsp_cfg.output_sample_rate;
        g_job.progress = ExtractProgress{};
        g_job.progress.target_out_samples = plan.target_out_samples;
        g_job.cancel_flag.store(false);

        g_job.worker = std::thread([paths, dsp_cfg, out_cfg, plan, channelize]() {
            OutputWriter writer;
            std::string run_err;
            ExtractProgress final_stats;
            auto progress = [](const ExtractProgress& p) {
                std::lock_guard<std::mutex> lock(g_job.mtx);
                g_job.progress = p;
            };
            bool ok;
            if (channelize) {
                ok = run_channelizer(paths, dsp_cfg, out_cfg, &g_job.cancel_flag,
                                     progress, final_stats, run_err);
            } else if ((ok = writer.open(out_cfg, dsp_cfg, run_err))) {
                {
                    std::lock_guard<std::mutex> lk2(g_job.mtx);
                    g_job.data_path = writer.data_path().string();
                    g_job.meta_path = writer.meta_path().string();
                }
                ok = run_extraction(
                    paths,
                    dsp_cfg,
                    writer,
                    &g_job.cancel_flag,
                    progress,
                    final_stats,
                    run_err);
                if (ok) {
                    ok = writer.finalize(plan, paths, run_err);
                } else {
                    writer.close();
                }
            }

            std::lock_guard<std::mutex> lk2(g_job.mtx);
            g_job.running = false;
            g_job.done = true;
            g_job.ok = ok;
            if (ok) {
                g_job.progress = final_stats;
                if (channelize) {
                    g_job.data_path = out_cfg.output_path.string();
                    g_job.meta_path = (out_cfg.output_path / "channels.csv").string();
                }
            } else {
                g_job.error = run_err;
            }
        });
    }

    std::ostringstream oss;
    oss << "{\"ok\":true,\"job_id\":" << g_job.job_id
        << ",\"pipeline\":\"" << json_escape(plan.summary) << "\"}";
    return HttpResponse{200, "application/json; charset=utf-8", oss.str()};
}

HttpResponse handle_status() {
    std::lock_guard<std::mutex> lk(g_job.mtx);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3);
    oss << "{\"ok\":true,"
        << "\"job_id\":" << g_job.job_id << ","
        << "\"channelize\":" << (g_job.channelize ? "true" : "false") << ","
        << "\"running\":" << (g_job.running ? "true" : "false") << ","
        << "\"done\":" << (g_job.done ? "true" : "false") << ","
        << "\"success\":" << (g_job.ok ? "true" : "false") << ","
        << "\"error\":\"" << json_escape(g_job.error) << "\","
        << "\"pipeline\":\"" << json_escape(g_job.pipeline_summary) << "\","
        << "\"data_path\":\"" << json_escape(g_job.data_path) << "\","
        << "\"meta_path\":\"" << json_escape(g_job.meta_path) << "\","
        << "\"output_format\":\"" << json_escape(g_job.output_format_str) << "\","
        << "\"output_sample_rate\":" << g_job.output_sample_rate << ","
        << "\"bytes_read\":" << g_job.progress.bytes_read << ","
        << "\"total_input_bytes_est\":" << g_job.progress.total_input_bytes_est << ","
        << "\"out_samples_written\":" << g_job.progress.out_samples_written << ","
        << "\"target_out_samples\":" << g_job.progress.target_out_samples << ","
        << "\"clipped_samples\":" << g_job.progress.clipped_samples << ","
        << "\"percent\":" << g_job.progress.percent << ","
        << "\"elapsed_sec\":" << g_job.progress.elapsed_sec << ","
        << "\"throughput_mb_s\":" << g_job.progress.throughput_mb_s << ","
        << "\"eta_sec\":" << g_job.progress.eta_sec
        << "}";
    return HttpResponse{200, "application/json; charset=utf-8", oss.str()};
}

HttpResponse handle_cancel() {
    g_job.cancel_flag.store(true);
    return HttpResponse{200, "application/json; charset=utf-8", "{\"ok\":true}"};
}

HttpResponse handle_output_spectrum(const std::string& query) {
    std::filesystem::path data_path;
    OutputFormat fmt;
    double fs = 0.0;
    {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (!g_job.done || !g_job.ok || g_job.channelize || g_job.data_path.empty()) {
            return json_error(400, "No completed output file available to preview.");
        }
        data_path = g_job.data_path;
        fmt = g_job.output_format;
        fs = g_job.output_sample_rate;
    }

    int req_fft = 16384;
    const std::string fft_param = get_query_param(query, "fft_size");
    if (!fft_param.empty()) {
        req_fft = std::atoi(fft_param.c_str());
    }
    const int psd_bins = std::min(std::max(req_fft, 256), 16384);

    SpectrumResult res;
    std::string err;
    if (!compute_output_spectrum(data_path, fmt, fs, req_fft, psd_bins, res, err)) {
        return json_error(400, err);
    }

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(2);
    oss << "{\"ok\":true,"
        << "\"sample_rate\":" << std::setprecision(6) << res.sample_rate << ","
        << "\"fft_size\":" << res.fft_size << ","
        << "\"psd_bins\":" << res.psd_bins << ","
        << "\"min_db\":" << std::setprecision(2) << res.min_db << ","
        << "\"max_db\":" << res.max_db << ","
        << "\"psd_db\":[";
    for (size_t i = 0; i < res.psd_db.size(); ++i) {
        if (i > 0) oss << ",";
        oss << res.psd_db[i];
    }
    oss << "]}";
    return HttpResponse{200, "application/json; charset=utf-8", oss.str()};
}

void handle_client(SocketType client_sock) {
    HttpRequest req;
    if (!read_http_request(client_sock, req)) {
        close_socket(client_sock);
        return;
    }

    HttpResponse res;
    if (req.method == "GET" && (req.path == "/" || req.path == "/index.html")) {
        res.status = 200;
        res.content_type = "text/html; charset=utf-8";
        res.body = std::string(kIndexHtml);
    } else if (req.method == "GET" && req.path == "/api/info") {
        std::ostringstream oss;
        oss << "{\"ok\":true,\"version\":\"1.0.0\",\"default_input_dir\":\""
            << json_escape(g_default_input_dir) << "\",\"is_windows\":"
#ifdef _WIN32
            << "true"
#else
            << "false"
#endif
            << "}";
        res = HttpResponse{200, "application/json; charset=utf-8", oss.str()};
    } else if (req.method == "GET" && req.path == "/api/browse") {
        res = handle_browse(get_query_param(req.query, "path"));
    } else if (req.method == "POST" && req.path == "/api/inspect") {
        res = handle_inspect(req.body);
    } else if (req.method == "POST" && req.path == "/api/spectrum") {
        res = handle_spectrum(req.body);
    } else if (req.method == "POST" && req.path == "/api/extract") {
        res = handle_extract(req.body);
    } else if (req.method == "GET" && req.path == "/api/status") {
        res = handle_status();
    } else if (req.method == "POST" && req.path == "/api/cancel") {
        res = handle_cancel();
    } else if (req.method == "GET" && req.path == "/api/output_spectrum") {
        res = handle_output_spectrum(req.query);
    } else {
        res = json_error(404, "Not found: " + req.path);
    }

    write_http_response(client_sock, res);
    close_socket(client_sock);
}

} // namespace

int run_web_server(const WebServerOptions& opts) {
    g_default_input_dir = opts.default_input_dir;
    g_shutdown.store(false);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

#ifdef _WIN32
    WSADATA wsa_data{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa_data) != 0) {
        std::cerr << "WSAStartup failed.\n";
        return 1;
    }
#endif

    SocketType listen_sock = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_sock == kInvalidSocket) {
        std::cerr << "Failed to create listening socket.\n";
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    int opt = 1;
#ifdef _WIN32
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
#else
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(opts.port);
    if (opts.host == "0.0.0.0" || opts.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else {
        if (inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
            std::cerr << "Invalid bind host address: " << opts.host << "\n";
            close_socket(listen_sock);
#ifdef _WIN32
            WSACleanup();
#endif
            return 1;
        }
    }

    if (::bind(listen_sock, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "Failed to bind to " << opts.host << ":" << opts.port
                  << " (port may already be in use).\n";
        close_socket(listen_sock);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    if (::listen(listen_sock, 16) != 0) {
        std::cerr << "Failed to listen on socket.\n";
        close_socket(listen_sock);
#ifdef _WIN32
        WSACleanup();
#endif
        return 1;
    }

    std::cout << "=========================================================\n"
              << "  sig_extract Web UI running!\n"
              << "  Local URL:  http://127.0.0.1:" << opts.port << "\n";
    if (opts.host == "0.0.0.0") {
        std::cout << "  LAN URL:    http://<this-server-ip>:" << opts.port << "\n";
    }
    std::cout << "  Press Ctrl+C to stop.\n"
              << "=========================================================\n"
              << std::flush;

    while (!g_shutdown.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(listen_sock, &rfds);
        timeval tv{};
        tv.tv_sec = 0;
        tv.tv_usec = 250000;

        int ready = ::select(static_cast<int>(listen_sock) + 1, &rfds, nullptr, nullptr, &tv);
        if (ready <= 0) continue;

        sockaddr_in cli_addr{};
        socklen_t cli_len = sizeof(cli_addr);
        SocketType client_sock = ::accept(listen_sock, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (client_sock == kInvalidSocket) continue;

        std::thread(handle_client, client_sock).detach();
    }

    close_socket(listen_sock);
    g_job.cancel_flag.store(true);
    {
        std::lock_guard<std::mutex> lk(g_job.mtx);
        if (g_job.worker.joinable()) {
            g_job.worker.join();
        }
    }

#ifdef _WIN32
    WSACleanup();
#endif
    std::cout << "\nServer stopped.\n";
    return 0;
}

} // namespace sig_extract

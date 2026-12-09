#pragma once

#include <cstdint>
#include <string>

namespace sig_extract {

struct WebServerOptions {
    std::string host = "0.0.0.0";
    uint16_t port = 8080;
    std::string default_input_dir;
};

// Starts the embedded HTTP/1.1 Web UI + REST API server (blocking until Ctrl-C).
int run_web_server(const WebServerOptions& opts);

} // namespace sig_extract

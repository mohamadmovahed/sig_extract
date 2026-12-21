#pragma once
#include "output_writer.hpp"

namespace sig_extract {
bool plan_channelizer(const DspConfig&, PipelinePlan&, std::string& error);

bool run_channelizer(const std::vector<std::filesystem::path>& paths, DspConfig cfg,
    OutputConfig output, std::atomic<bool>* cancel,
    const std::function<void(const ExtractProgress&)>& progress,
    ExtractProgress& stats, std::string& error);
}

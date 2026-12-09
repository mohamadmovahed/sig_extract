#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace sig_extract {

// Frame layout for 3 interleaved complex int16 (ci16) channels:
// [ch0_I, ch0_Q, ch1_I, ch1_Q, ch2_I, ch2_Q] = 6 x int16_t = 12 bytes
inline constexpr uint64_t kNumChannels = 3;
inline constexpr uint64_t kBytesPerSample = 4; // int16 I + int16 Q
inline constexpr uint64_t kBytesPerFrame = kNumChannels * kBytesPerSample; // 12 bytes

struct ChunkInfo {
    std::filesystem::path path;
    uint64_t size_bytes = 0;
    uint64_t start_byte = 0; // Cumulative byte offset in the logical stream
};

// Natural-order comparison (e.g. chunk_2.bin < chunk_10.bin)
bool natural_less(const std::string& a, const std::string& b);

// Discover chunk files from a directory (optionally filtered by substring/extension) or single file
std::vector<std::filesystem::path> discover_chunks(
    const std::filesystem::path& input_path,
    const std::string& pattern = "");

// Continuous 64-bit logical byte-stream reader across multiple chunk files.
// Seamlessly stitches frames across chunk boundaries even when individual chunk
// sizes are NOT a multiple of 12 bytes (3 IQ samples) or 4 bytes (1 IQ sample).
class ChunkStreamReader {
public:
    ChunkStreamReader() = default;
    ~ChunkStreamReader();

    ChunkStreamReader(const ChunkStreamReader&) = delete;
    ChunkStreamReader& operator=(const ChunkStreamReader&) = delete;

    // Open an ordered list of chunk files and inspect their 64-bit sizes.
    bool open(const std::vector<std::filesystem::path>& paths, std::string& err);
    void close();

    // Seek to an exact frame index (0-based) in the logical stream.
    bool seek_frame(uint64_t frame_index, std::string& err);

    // Seek to an exact byte offset in the logical stream.
    bool seek_byte(uint64_t byte_offset, std::string& err);

    // Read up to `max_frames` complete 3-channel frames (12 bytes each) into `dst`.
    // Stitches bytes across chunk boundaries seamlessly.
    // Returns the number of complete frames read (0 on EOF).
    size_t read_frames(int16_t* dst, size_t max_frames, std::string& err);

    uint64_t total_bytes() const { return total_bytes_; }
    uint64_t total_frames() const { return total_bytes_ / kBytesPerFrame; }
    uint64_t current_byte() const { return current_byte_; }
    uint64_t current_frame() const { return current_byte_ / kBytesPerFrame; }
    const std::vector<ChunkInfo>& chunks() const { return chunks_; }

    // Number of chunks whose individual byte length is not a multiple of 12 bytes
    size_t unaligned_chunk_count() const;

private:
    bool open_chunk_at(size_t idx, uint64_t local_offset, std::string& err);

    std::vector<ChunkInfo> chunks_;
    uint64_t total_bytes_ = 0;
    uint64_t current_byte_ = 0;
    size_t current_chunk_idx_ = 0;
    uint64_t current_chunk_pos_ = 0;
    std::FILE* fp_ = nullptr;
};

} // namespace sig_extract

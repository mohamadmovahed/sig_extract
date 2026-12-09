#include "chunk_reader.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>

#ifdef _WIN32
#include <io.h>
#endif

namespace sig_extract {

namespace {

std::FILE* open_file_rb(const std::filesystem::path& p) {
#ifdef _WIN32
    return _wfopen(p.wstring().c_str(), L"rb");
#else
    return std::fopen(p.c_str(), "rb");
#endif
}

bool seek_file_64(std::FILE* fp, uint64_t offset) {
#ifdef _WIN32
    return _fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

// Simple wildcard match supporting '*' and '?' (case-insensitive)
bool wildcard_match(const std::string& pattern, const std::string& text) {
    size_t p = 0, t = 0;
    size_t star_p = std::string::npos, star_t = 0;
    while (t < text.size()) {
        if (p < pattern.size() &&
            (pattern[p] == '?' ||
             std::tolower(static_cast<unsigned char>(pattern[p])) ==
                 std::tolower(static_cast<unsigned char>(text[t])))) {
            ++p;
            ++t;
        } else if (p < pattern.size() && pattern[p] == '*') {
            star_p = p++;
            star_t = t;
        } else if (star_p != std::string::npos) {
            p = star_p + 1;
            t = ++star_t;
        } else {
            return false;
        }
    }
    while (p < pattern.size() && pattern[p] == '*') {
        ++p;
    }
    return p == pattern.size();
}

} // namespace

bool natural_less(const std::string& a, const std::string& b) {
    size_t ia = 0, ib = 0;
    while (ia < a.size() && ib < b.size()) {
        unsigned char ca = static_cast<unsigned char>(a[ia]);
        unsigned char cb = static_cast<unsigned char>(b[ib]);
        if (std::isdigit(ca) && std::isdigit(cb)) {
            // Skip leading zeros while tracking run length
            size_t sa = ia, sb = ib;
            while (ia < a.size() && std::isdigit(static_cast<unsigned char>(a[ia]))) ++ia;
            while (ib < b.size() && std::isdigit(static_cast<unsigned char>(b[ib]))) ++ib;

            size_t za = sa, zb = sb;
            while (za < ia && a[za] == '0') ++za;
            while (zb < ib && b[zb] == '0') ++zb;

            size_t len_a = ia - za;
            size_t len_b = ib - zb;
            if (len_a != len_b) return len_a < len_b;
            for (size_t k = 0; k < len_a; ++k) {
                if (a[za + k] != b[zb + k]) return a[za + k] < b[zb + k];
            }
            // Equal numeric value: shorter leading-zero run first
            if ((ia - sa) != (ib - sb)) return (ia - sa) < (ib - sb);
        } else {
            unsigned char la = static_cast<unsigned char>(std::tolower(ca));
            unsigned char lb = static_cast<unsigned char>(std::tolower(cb));
            if (la != lb) return la < lb;
            if (ca != cb) return ca < cb;
            ++ia;
            ++ib;
        }
    }
    return ia == a.size() && ib < b.size();
}

std::vector<std::filesystem::path> discover_chunks(
    const std::filesystem::path& input_path,
    const std::string& pattern) {
    std::vector<std::filesystem::path> out;
    std::error_code ec;
    if (!std::filesystem::exists(input_path, ec)) {
        return out;
    }
    if (std::filesystem::is_regular_file(input_path, ec)) {
        out.push_back(input_path);
        return out;
    }
    if (!std::filesystem::is_directory(input_path, ec)) {
        return out;
    }

    for (const auto& entry : std::filesystem::directory_iterator(input_path, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        const auto name = entry.path().filename().string();
        if (!name.empty() && name[0] == '.') continue;
        if (!pattern.empty() && !wildcard_match(pattern, name)) continue;
        out.push_back(entry.path());
    }

    std::sort(out.begin(), out.end(), [](const std::filesystem::path& a, const std::filesystem::path& b) {
        return natural_less(a.filename().string(), b.filename().string());
    });
    return out;
}

ChunkStreamReader::~ChunkStreamReader() {
    close();
}

void ChunkStreamReader::close() {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    chunks_.clear();
    total_bytes_ = 0;
    current_byte_ = 0;
    current_chunk_idx_ = 0;
    current_chunk_pos_ = 0;
}

bool ChunkStreamReader::open(const std::vector<std::filesystem::path>& paths, std::string& err) {
    close();
    if (paths.empty()) {
        err = "No chunk files provided.";
        return false;
    }

    uint64_t cumulative = 0;
    chunks_.reserve(paths.size());
    for (const auto& p : paths) {
        std::error_code ec;
        if (!std::filesystem::exists(p, ec) || !std::filesystem::is_regular_file(p, ec)) {
            err = "Chunk file not found or not a regular file: " + p.string();
            close();
            return false;
        }
        uint64_t sz = std::filesystem::file_size(p, ec);
        if (ec) {
            err = "Failed to stat chunk file: " + p.string() + " (" + ec.message() + ")";
            close();
            return false;
        }
        if (sz == 0) continue; // Ignore empty chunks safely
        chunks_.push_back(ChunkInfo{p, sz, cumulative});
        cumulative += sz;
    }

    if (chunks_.empty()) {
        err = "All provided chunk files are empty.";
        return false;
    }

    total_bytes_ = cumulative;
    return seek_byte(0, err);
}

bool ChunkStreamReader::open_chunk_at(size_t idx, uint64_t local_offset, std::string& err) {
    if (fp_) {
        std::fclose(fp_);
        fp_ = nullptr;
    }
    if (idx >= chunks_.size()) {
        current_chunk_idx_ = chunks_.size();
        current_chunk_pos_ = 0;
        return true;
    }

    fp_ = open_file_rb(chunks_[idx].path);
    if (!fp_) {
        err = "Failed to open chunk file: " + chunks_[idx].path.string();
        return false;
    }

    // Use a large stdio buffer (4 MB) to reduce syscalls on multi-GB files
    std::setvbuf(fp_, nullptr, _IOFBF, 4 * 1024 * 1024);

    if (local_offset > 0) {
        if (!seek_file_64(fp_, local_offset)) {
            err = "Failed to seek inside chunk file: " + chunks_[idx].path.string();
            std::fclose(fp_);
            fp_ = nullptr;
            return false;
        }
    }
    current_chunk_idx_ = idx;
    current_chunk_pos_ = local_offset;
    return true;
}

bool ChunkStreamReader::seek_frame(uint64_t frame_index, std::string& err) {
    return seek_byte(frame_index * kBytesPerFrame, err);
}

bool ChunkStreamReader::seek_byte(uint64_t byte_offset, std::string& err) {
    if (byte_offset >= total_bytes_) {
        if (fp_) {
            std::fclose(fp_);
            fp_ = nullptr;
        }
        current_byte_ = total_bytes_;
        current_chunk_idx_ = chunks_.size();
        current_chunk_pos_ = 0;
        return true;
    }

    // Binary search for the chunk containing byte_offset
    size_t lo = 0, hi = chunks_.size();
    while (lo + 1 < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (chunks_[mid].start_byte <= byte_offset) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    uint64_t local_off = byte_offset - chunks_[lo].start_byte;
    if (!open_chunk_at(lo, local_off, err)) {
        return false;
    }
    current_byte_ = byte_offset;
    return true;
}

size_t ChunkStreamReader::read_frames(int16_t* dst, size_t max_frames, std::string& err) {
    if (max_frames == 0 || current_chunk_idx_ >= chunks_.size()) {
        return 0;
    }

    uint8_t* out = reinterpret_cast<uint8_t*>(dst);
    const size_t want_bytes = max_frames * static_cast<size_t>(kBytesPerFrame);
    size_t filled = 0;

    while (filled < want_bytes && current_chunk_idx_ < chunks_.size()) {
        if (!fp_) {
            if (!open_chunk_at(current_chunk_idx_, 0, err)) {
                return 0;
            }
        }

        const uint64_t chunk_rem = chunks_[current_chunk_idx_].size_bytes - current_chunk_pos_;
        if (chunk_rem == 0) {
            // Advance directly to next chunk
            if (!open_chunk_at(current_chunk_idx_ + 1, 0, err)) {
                return 0;
            }
            continue;
        }

        const size_t to_read = static_cast<size_t>(
            std::min<uint64_t>(want_bytes - filled, chunk_rem));
        const size_t got = std::fread(out + filled, 1, to_read, fp_);
        if (got == 0) {
            if (std::ferror(fp_)) {
                err = "Read error in chunk file: " + chunks_[current_chunk_idx_].path.string();
                return 0;
            }
            // Unexpected early EOF; advance to next chunk
            if (!open_chunk_at(current_chunk_idx_ + 1, 0, err)) {
                return 0;
            }
            continue;
        }

        filled += got;
        current_chunk_pos_ += got;
        current_byte_ += got;

        if (current_chunk_pos_ >= chunks_[current_chunk_idx_].size_bytes) {
            if (!open_chunk_at(current_chunk_idx_ + 1, 0, err)) {
                return 0;
            }
        }
    }

    // Only return complete 12-byte frames.
    // Note: partial bytes (<12) can only remain at the very end of the final chunk.
    return filled / static_cast<size_t>(kBytesPerFrame);
}

size_t ChunkStreamReader::unaligned_chunk_count() const {
    size_t count = 0;
    for (const auto& c : chunks_) {
        if ((c.size_bytes % kBytesPerFrame) != 0) {
            ++count;
        }
    }
    return count;
}

} // namespace sig_extract

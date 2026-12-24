# sig_extract

High-performance subband extractor for **3-channel 64 MSPS interleaved `ci16`** multi-chunk IQ captures, built with **C++17 + VOLK + FFTW3f** and an **embedded Web UI** (plus full CLI).

## Features

- **Seamless Multi-Chunk Stitching (64-bit offsets):** Treats ordered chunk files (e.g., 4 GB chunks) as one continuous logical byte stream. Handles chunks whose size is **not** a multiple of 3 IQ samples (12 bytes) or even 1 IQ sample (4 bytes), with fast 64-bit seeking to any `--start` offset.
- **High-Speed SIMD DSP (VOLK + FFTW3f):**
  - 2-thread reader/DSP pipeline overlapping disk I/O with processing.
  - Phase-continuous Digital Down-Conversion (DDC) with exact double-precision block re-anchoring (zero drift over hours of 64 MSPS captures).
  - Cascaded 2:1 half-band FIR decimators + FFTW3f overlap-save sharp channel filter (>85–95 dB stopband rejection).
  - **Fractional output sample rates** via a 256-phase linearly interpolated Kaiser-sinc VOLK polyphase resampler (automatically bypassed for exact integer divisors of 64 MHz).
- **Selectable Output Formats:** `cf32`, `ci16` (with optional gain and clip reporting), `sigmf-cf32`, and `sigmf-ci16` (SigMF v1.0.0 `.sigmf-data` + `.sigmf-meta`).
- **Embedded Web UI (Zero Runtime Dependencies):** Single executable with interactive HTML5 Canvas PSD + waterfall preview, click-and-drag subband selection, server-side folder/drive browser, live progress/throughput/ETA, and output spectrum verification.

---

## Deploying on Windows Server 2016

No compiler, Python, Node.js, or Visual C++ Redistributable is required on Windows Server 2016:

1. Download **`sig_extract-windows-x64.zip`** from the GitHub **Releases** page (or Actions build artifacts).
2. Extract the zip anywhere on the server (e.g., `C:\Tools\sig_extract\`).
3. Double-click **`start_ui.bat`** (or run `sig_extract.exe --ui --port 8080` from PowerShell/CMD).
4. Open **`http://<server-ip>:8080`** from Chrome/Edge/Firefox on your workstation (or `http://127.0.0.1:8080` locally if a modern browser is installed on the server).
   - *Note:* If accessing from another PC over LAN, allow inbound TCP port `8080` in Windows Firewall.

*(The Windows build uses baseline SSE4.2 instructions for our own code while VOLK and FFTW3f automatically detect and dispatch SSE4.2 / AVX / AVX2 / AVX-512 at runtime, so it runs safely on any Windows Server 2016 x64 CPU.)*

---

## Split a 64 MSPS input into 320 channels

In the web UI, load a recording, choose input 0, 1 or 2 and select **200 kHz channelizer**.
Click the spectrum to see the channel number and center frequency below the plot.
To tune channel 160, enter the offset in MHz or focus its center field and click the spectrum once.
Set start and duration in seconds,
choose a **new output directory**, then select **Export 320 channels**.

```bash
sig_extract --input /data/session --pattern "*.bin" --channel 1 --channelize --offset 100k --start 5.5 --duration 10 --format sigmf-ci16 --output /data/bank01
```

The 320-point polyphase FFT filter bank produces one complex stream per channel at
200 kS/s. Channel 160 is centered on the specified offset. Channel k is centered
at `offset + (k - 160) × 200 kHz`, wrapped into [−32, +32) MHz. With a zero offset
channel 000 straddles the capture boundary. Use +100 kHz to center the outermost
channels at ±31.9 MHz. The filter rolls off near each channel edge and reaches
half amplitude at ±100 kHz. Tune the grid to keep signals of interest near a center.

- Omit `--rate` and `--bw` in this mode. The web API accepts `"channelize": true` on `POST /api/extract`.
- Start rounds to the nearest input frame. Duration rounds to the nearest output sample per channel. The requested interval must fit in the recording.
- Files run from `ch_000` through `ch_319`. The completed export includes `channels.csv` with file names, offsets, RF centers (using `--rf-freq`) and rates. SigMF adds one metadata file per stream.
- Allow 256 MB/s of recording for ci16 or 512 MB/s for cf32. The process opens 320 output files concurrently. Cancellation or write failure can leave partial files. Choose a fresh directory for a retry.

## Single-subband acceleration

The portable x64 build selects AVX2 at runtime for input conversion and the
29-tap half-band filters on supported CPUs. Choose **Portable** or pass
`--portable` to disable these custom AVX2 kernels. VOLK and FFTW retain their
own dispatch. No compilation on the destination machine is needed.

**DSP threads** or `--threads auto` uses half the logical CPU count, rounded
down and limited to 1–4 DSP threads. Use `--threads 1` through `--threads 32`
to override the limit. The reader runs separately. Only large conversion
and half-band batches use additional threads. The pipeline summary reports
the kernel selection and thread limit. The web API accepts integer `threads`
(0 for auto) and boolean `portable`. These settings do not affect channelization.

## CLI Usage Examples

Inspect detected chunks and total duration:
```bash
sig_extract --inspect --input D:\captures\session1 --pattern "*.bin"
```

Extract 10 seconds from Channel 1 starting at 5.5 s, centered at +12.5 MHz, resampled to fractional **2.4 MSPS**, saved as **SigMF (`cf32`)**:
```bash
sig_extract --input D:\captures\session1 --channel 1 --offset 12.5M --bw 1.8M --rate 2.4M --start 5.5 --duration 10 --format sigmf-cf32 --output D:\out\band1
```

Extract 30 seconds from Channel 0 at -7.25 MHz, resampled to **48 kSPS**, saved as **`ci16`**:
```bash
sig_extract --input D:\captures\session1 --channel 0 --offset -7.25M --bw 36k --rate 48k --start 0 --duration 30 --format ci16 --output D:\out\narrow.ci16
```

Launch the embedded Web UI on a custom port:
```bash
sig_extract --ui --host 0.0.0.0 --port 8080 --input D:\captures\session1
```

---

## Building from Source (Linux)

Requires `g++` (C++17), `cmake`, `ninja`, `pkg-config`, `libvolk-dev`, and `libfftw3-dev`:
```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

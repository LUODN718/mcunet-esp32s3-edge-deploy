# MCUNet-ESP32S3: End-to-End TinyML Edge Deployment & Dual-Model Inference System

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![ESP-IDF](https://img.shields.io/badge/ESP--IDF-v5.4.4-E7352C?logo=espressif&logoColor=white)](firmware/esp32s3_dual)
[![TFLM](https://img.shields.io/badge/Runtime-TFLM%20%2B%20ESP--NN-FF6F00?logo=tensorflow&logoColor=white)](firmware/esp32s3_dual/main/main.cc)
[![PySide6](https://img.shields.io/badge/Desktop%20UI-PySide6-41CD52?logo=qt&logoColor=white)](desktop_ui/main.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end, hardware-verified **TinyML edge deployment engineering repository** implementing the full pipeline from PyTorch checkpoints to real-time dual-model ImageNet-1K inference (**MCUNet-in2** & **DCR2**) on **ESP32-S3 (N16R8)** with live `640×480 @ 20+ FPS` USB OTG camera streaming and a modern dark-theme **PySide6** desktop console.

## Live Hardware Demo

![MCUNet-in2 & DCR2 Live Hardware Demo](docs/demo.gif)

> Recorded on **ESP32-S3-N16R8** over native **USB OTG** (`/dev/cu.usbmodem*`): real-time `640×480` OV2640 hardware JPEG streaming + zero-pause hot-swap between **MCUNet-in2** (`1,075 ms`, `529 KB`) and **DCR2** (`782 ms`, `467 KB`, **-27.3% latency**). Full-resolution MP4: [docs/demo.mp4](docs/demo.mp4).

---

## Key Engineering Highlights

* **Full-Stack Model Conversion & Numerical Verification**: PyTorch (`.pth`) → ONNX (FP32, Conv+BN folded, max absolute error `8.58e-6 < 1e-5` vs. PyTorch) → `onnx2tf` (NCHW-to-NHWC layout transformation) → full-integer **INT8 PTQ TFLite** (`2.80 MB → 0.95 MB`, **2.95× compression**).
* **Dual ImageNet-1K Co-Residency & Zero-Pause Hot-Swap**: Embeds both **MCUNet-in2** (official baseline, `160×160`, 987 KB) and **DCR2 Path 0** (dynamic channel routed INT8 model, `160×160`, 962 KB) in a single `2.32 MB` firmware image. Both models share a single 16-byte aligned **1 MB PSRAM tensor arena**, using C++ **placement `new`** to hot-swap `tflite::MicroInterpreter` in-place (`A5 5A 02 00/01`) **without stopping the live camera stream**.
* **Native USB OTG (`USB-Serial/JTAG`) High-Speed Streaming (`640×480 @ 20+ FPS`)**: Switches host communication from CH340 UART (`45 KB/s`) to ESP32-S3 native Full-Speed USB (`12 Mbps`), streaming hardware-encoded `640×480` full-color OV2640 JPEG frames with horizontal mirror directly from **Core 0** (~0.1 ms copy overhead), while **Core 1** independently handles JPEG decoding and TFLM + ESP-NN SIMD inference with zero frame stutter.
* **Memory Hierarchy & Cache Optimization**: Tuning ESP32-S3 data cache (`32 KB → 64 KB`), cache line width (`32 B → 64 B`), and flash bus (`80 MHz QIO`) reduced MCUNet-in2 on-device inference latency from **`1583 ms → 1013 ms`**, while **DCR2 Path 0** runs in **`764–782 ms` (`-27.3%` latency, `1.37×` speedup)** using **`467 KB`** peak arena (`-62 KB` vs. `529 KB`).
* **Modern Dark-Theme PySide6 Edge Vision Console**: Features a dedicated background USB reader thread with strict JPEG SOI/EOI validation (zero frame tearing or queue lag), live FPS overlay, one-click segmented hot-swap (`MCUNet-in2 ↔ DCR2`), Top-5 logit bars, and CSV benchmark export.
* **Modern C++17 Reference Module**: Standalone CMake C++17 pre-/post-processing reference implementing RAII `ScopedTimer`, zero-copy `const &` tensor passing, INT8 quantization with saturation clamping, and numerically stable Softmax Top-5 ranking (`-O3` auto-vectorized speedup: `0.50 ms → 0.15 ms`).

---

## System Architecture

![System Architecture](docs/system_architecture.png)

---

## Hardware Benchmark Results (ESP32-S3 N16R8 @ 240 MHz)

![Benchmark Results](docs/benchmark_results.png)

| Metric | MCUNet-in2 (Baseline) | DCR2 Path 0 (Routed) | Notes |
| :--- | :---: | :---: | :--- |
| **Task & Input Tensor** | ImageNet-1K · `1×160×160×3` (`int8`) | ImageNet-1K · `1×160×160×3` (`int8`) | Zero-float `-128` quantization |
| **Model Size (Flash)** | `987 KB` *(FP32 ONNX: `2.80 MB`)* | `962 KB` | Combined firmware: `2.32 MB` (15% of 15 MB partition) |
| **Peak Tensor Arena (PSRAM)** | **`529 KB`** | **`467 KB`** (**-11.7%**) | Shared 1024 KB 16B-aligned static pool |
| **On-Board Latency (UART Image)** | `1,053 ms` | **`764 ms`** (**-27.4%**) | Verified identical Top-5 on `demo16` |
| **On-Board Latency (Live Cam Median)** | `1,075 ms` | **`782 ms`** (**-27.3%**, **1.37×**) | Core 1 async TFLM + ESP-NN PIE SIMD |
| **Live Preview Stream (USB OTG)** | **`640×480 @ 20+ FPS`** | **`640×480 @ 20+ FPS`** | Core 0 hardware JPEG passthrough, zero stutter |

---

### Wire Protocol (Native USB OTG `USB-Serial/JTAG`)

| Command (Host → ESP32) | Description | Response (ESP32 → Host) |
| :--- | :--- | :--- |
| `A5 5A 01` | Query hardware & active model info | `INFO ...` / `CAPS ...` / `MODEL id=... arena_used_kb=...` |
| `A5 5A 02 00` | Hot-swap active model to **DCR2 (`160×160`)** | `SWITCH ok model=dcr2 input=160x160x3 arena_used_kb=467` |
| `A5 5A 02 01` | Hot-swap active model to **MCUNet-in2 (`160×160`)** | `SWITCH ok model=in2 input=160x160x3 arena_used_kb=529` |
| `A5 5A 03` | Single `640×480` camera snapshot + inference | `CAMJPG <len>\n<jpeg>` + `IN2 model=... top1=... top5=...` |
| `A5 5A 05 01` / `00` | Start / Stop dual-core async camera stream | `STREAM on/off` + continuous `CAMJPG` & async `IN2` results |
| `AA BB <rgb_int8> <xor16>` | Host-side `160×160` image inference | `IN2 model=<in2\|dcr2> top1=... top5=... infer_ms=...` |

---

## Repository Structure

```text
mcunet-esp32s3-edge-deploy/
├── CMakeLists.txt                # Host C++17 build system (Release -O3)
├── include/                      # C++17 headers (timer.hpp, preprocess.hpp, postprocess.hpp)
├── src/                          # C++17 implementations & host benchmark driver
├── scripts/                      # Offline conversion & verification (PyTorch -> ONNX -> INT8 TFLite)
├── firmware/esp32s3_dual/        # ESP-IDF 5.4 dual-model + OV2640/OV3660 camera + FreeRTOS firmware
├── desktop_ui/                   # PySide6 dual-model real-time visualization workbench + ImageNet-1K labels
├── docs/                         # Architecture & benchmark figures
├── requirements.txt              # Python dependencies
└── LICENSE                       # MIT License
```

---

## Quick Start

### 1. Build & Run Host C++17 Reference
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/mcunet_demo
```

### 2. Offline Model Conversion (`PyTorch → ONNX → INT8 TFLite`)
```bash
pip install -r requirements.txt
python scripts/export_onnx.py
onnx2tf -i models/mcunet_in2.onnx -o models/tf_saved_model -ois input:1,3,160,160
python scripts/quantize_int8.py
```

### 3. Build & Flash ESP32-S3 Firmware (ESP-IDF v5.4)
```bash
cd firmware/esp32s3_dual
# Both INT8 TFLite models (mcunet-256kb-1mb_imagenet.tflite & dcr2_path0_imagenet.tflite) are included in main/model/
idf.py set-target esp32s3
idf.py build
# Connect via the native USB OTG port (/dev/cu.usbmodem* on macOS)
idf.py -p /dev/cu.usbmodemXXXX flash
```

### 4. Launch PySide6 Desktop Workbench
```bash
python desktop_ui/main.py
```

---

## Author
**LUODN718** · B.Eng. in Electronic and Information Engineering, Macau University of Science and Technology (MUST).

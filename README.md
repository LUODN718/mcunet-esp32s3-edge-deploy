# MCUNet-ESP32S3: End-to-End TinyML Edge Deployment & Dual-Model Inference System

[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![ESP-IDF](https://img.shields.io/badge/ESP--IDF-v5.4.4-E7352C?logo=espressif&logoColor=white)](firmware/esp32s3_dual)
[![TFLM](https://img.shields.io/badge/Runtime-TFLM%20%2B%20ESP--NN-FF6F00?logo=tensorflow&logoColor=white)](firmware/esp32s3_dual/main/main.cc)
[![PySide6](https://img.shields.io/badge/Desktop%20UI-PySide6-41CD52?logo=qt&logoColor=white)](desktop_ui/main.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An end-to-end, hardware-verified **TinyML edge deployment engineering repository** implementing the full pipeline from PyTorch checkpoints to real-time dual-model inference on **ESP32-S3 (N16R8)** with live onboard camera streaming and a cross-platform **PySide6** desktop workbench.

---

## Key Engineering Highlights

* **Full-Stack Model Conversion & Numerical Verification**: PyTorch (`.pth`) → ONNX (FP32, Conv+BN folded, max absolute error `8.58e-6 < 1e-5` vs. PyTorch) → `onnx2tf` (NCHW-to-NHWC layout transformation) → full-integer **INT8 PTQ TFLite** (`2.80 MB → 0.95 MB`, **2.95× compression**).
* **Dual-Model Co-Residency & Zero-Fragmentation Hot-Swap**: Embeds both **MCUNet-in2** (ImageNet-1K, `160×160`, 987 KB) and **MCUNet-vww1** (Visual Wake Words, `80×80`, 621 KB) in a single `2.00 MB` firmware image. Both models share a single 16-byte aligned **1 MB PSRAM tensor arena**, using C++ **placement `new`** to reconstruct `tflite::MicroInterpreter` in-place via UART commands (`A5 5A 02 00/01`) with zero heap fragmentation.
* **Memory Hierarchy & Cache Optimization (+45% Speedup)**: Tuning ESP32-S3 data cache (`32 KB → 64 KB`), cache line width (`32 B → 64 B`), and flash bus (`80 MHz QIO`) reduced on-device inference latency from **`1583 ms → 1093 ms`** on MCUNet-in2 (**1.45×**) and **`278 ms → 198 ms`** on MCUNet-vww1 (**1.40×**, ~5 FPS) without modifying network topology.
* **FreeRTOS Dual-Core Asynchronous Pipeline**: Decouples camera capture & UART JPEG streaming (**Core 0**, `11–12 FPS`) from TFLM + ESP-NN SIMD inference (**Core 1**) with `Mutex` synchronization and binary semaphores, eliminating serial blocking and packet interleaving.
* **Modern C++17 Reference Module**: Standalone CMake C++17 pre-/post-processing reference implementing RAII `ScopedTimer`, zero-copy `const &` tensor passing, INT8 quantization with saturation clamping, and numerically stable Softmax Top-5 ranking (`-O3` auto-vectorized speedup: `0.50 ms → 0.15 ms`).

---

## System Architecture

![System Architecture](docs/system_architecture.png)

---

## Hardware Benchmark Results (ESP32-S3 N16R8 @ 240 MHz)

![Benchmark Results](docs/benchmark_results.png)

| Metric | MCUNet-in2 (ImageNet-1K) | MCUNet-vww1 (Person / No-Person) | Notes |
| :--- | :---: | :---: | :--- |
| **Input Tensor** | `1×160×160×3` (`int8`, NHWC) | `1×80×80×3` (`int8`, NHWC) | Zero-float `-128` quantization |
| **Model Size (Flash)** | `987 KB` *(FP32 ONNX: `2.80 MB`)* | `621 KB` | Combined firmware: `2.00 MB` (13% of 15 MB partition) |
| **Peak Tensor Arena (PSRAM)** | **`529 KB`** | **`220 KB`** | Shared 1024 KB 16B-aligned static pool |
| **Latency (Baseline, 32KB Cache)** | `1583 ms` | `278 ms` | ESP-NN 128-bit PIE SIMD enabled |
| **Latency (Tuned, 64KB Cache + QIO)** | **`1093 ms`** (**-31%**) | **`198 ms`** (**-29%**, ~5 FPS) | Data Cache 64KB, 64B Line, 80MHz QIO |
| **Dual-Core Preview Stream FPS** | **`12.0 FPS`** | **`11.2 FPS`** | Core 0 camera stream + Core 1 async TFLM |

---

## Live Hardware Demo

> **Demo Media Placeholder** — Place your recorded screenshots or GIFs under `docs/` (`demo_in2.png`, `demo_vww.png`, or `demo.gif`) and uncomment the markdown below:
>
> ```markdown
> ![MCUNet-in2 & VWW Dual-Model Live Demo](docs/demo.gif)
> ```

### Serial Wire Protocol (`UART0 @ 460800 bps, 8N1`)

| Command (Host → ESP32) | Description | Response (ESP32 → Host) |
| :--- | :--- | :--- |
| `A5 5A 01` | Query hardware & active model info | `INFO ...` / `CAPS ...` / `MODEL id=... arena_used_kb=...` |
| `A5 5A 02 00` | Hot-swap active model to **VWW (`80×80`)** | `SWITCH ok model=vww arena_used_kb=220` |
| `A5 5A 02 01` | Hot-swap active model to **IN2 (`160×160`)** | `SWITCH ok model=in2 arena_used_kb=529` |
| `A5 5A 03` | Single onboard camera capture + inference | `CAMJPG <len>\n<jpeg>` + `IN2 ...` / `VWW ...` |
| `A5 5A 05 01` / `00` | Start / Stop dual-core async camera stream | `STREAM on/off` + continuous `CAMJPG` & async results |
| `AA BB <rgb_int8> <xor16>` | Host-side image inference | `IN2 top1=... top5=...` or VWW 6-byte frame |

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
# Place mcunet-256kb-1mb_imagenet.tflite and mcunet-vww1.tflite in main/model/
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/cu.usbserial-XXXX -b 460800 flash
```

### 4. Launch PySide6 Desktop Workbench
```bash
python desktop_ui/main.py
```

---

## Author
**LUODN718** · B.Eng. in Electronic and Information Engineering, Macau University of Science and Technology (MUST).

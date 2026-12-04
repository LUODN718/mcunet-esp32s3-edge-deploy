# MCUNet Edge Deployment (PyTorch → ONNX → INT8 TFLite → ESP32-S3 Dual-Model + Desktop UI)

从零构建的端侧深度学习模型全链路部署工程：覆盖 **PyTorch 导出 ONNX（Conv+BN 融合与精度对齐）→ `onnx2tf` NCHW/NHWC 重排与 INT8 全整数量化 → 现代 C++17 前后处理与内存优化 → ESP32-S3 双模型同板热切换 + FreeRTOS 双核异步摄像头推理 → PySide6 桌面可视化工作台**。

---

## 1. 仓库结构
```text
mcunet_cpp_deploy/
├── CMakeLists.txt             # Mac/Linux 本地 C++17 构建配置（Release -O3）
├── include/ & src/            # 纯 C++17 前后处理（RAII 计时器、归一化/INT8量化、防溢出 Softmax Top-5）
├── scripts/                   # Python 离线转换流水线（export_onnx.py / quantize_int8.py / inspect_tflite.py）
├── models/                    # 转换产物（.onnx / .tflite，由 .gitignore 忽略）
├── firmware/esp32s3_dual/     # ESP32-S3 N16R8 双模型热切换 + 摄像头 + FreeRTOS 双核异步固件（ESP-IDF 5.4）
└── desktop_ui/                # PySide6 桌面端双模型可视化推理工作台（含 ImageNet 1000 类标签）
```

---

## 2. 真机实测性能（ESP32-S3 N16R8, 240 MHz, TFLM + ESP-NN）

| 指标 | MCUNet-in2 (ImageNet 1000 类) | MCUNet-vww1 (有人/无人) | 说明 |
| :--- | :---: | :---: | :--- |
| 输入尺寸 / 精度 | `160×160×3` INT8 | `80×80×3` INT8 | 原生 NHWC，零浮点 `-128` 量化 |
| 权重体积（Flash） | `987 KB`（FP32 ONNX `2.80 MB`） | `621 KB` | 同板双模型总固件仅 `2.00 MB` |
| Arena 峰值内存（PSRAM） | **`529 KB`** | **`220 KB`** | 共享 1 MB 16B 对齐 Arena，Placement New 零碎片热切换 |
| 推理延迟（优化前 32KB Cache） | `1583 ms` | `278 ms` | 默认 Flash / 32 KB Data Cache |
| 推理延迟（优化后 64KB Cache + 80MHz QIO） | **`1093 ms`**（**+45%**） | **`198 ms`**（**+40%**, 5 FPS） | Data Cache 64KB + 64B Line + QIO 80MHz |
| 摄像头实时预览帧率（FreeRTOS 双核） | **`12.0 FPS`** | **`11.2 FPS`** | Core 0 采集推流 + Core 1 后台 TFLM 推理（Mutex 互斥保护） |

---

## 3. 快速运行

### ① 本地 C++17 前后处理验证
```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/mcunet_demo
```

### ② 离线模型转换（PyTorch → ONNX → INT8 TFLite）
```bash
conda activate esp-yolo
python scripts/export_onnx.py
onnx2tf -i models/mcunet_in2.onnx -o models/tf_saved_model -ois input:1,3,160,160
python scripts/quantize_int8.py
```

### ③ 启动桌面端可视化 UI（演示 Demo）
直接双击桌面 **`MCUNet 图片推理.app`**，或终端运行：
```bash
conda activate STM32-GUI
python desktop_ui/main.py
```

---

## 后续专题深挖书签
- [ ] **ONNX 进阶**：`onnxsim` 图化简、`onnx-graphsurgeon` 手动改图、动态 Shape 排坑（结合 `SegDis / PVT-v2`）
- [ ] **算子优化 & TensorRT**：Conv+BN 融合公式、im2col + GEMM、TensorRT C++ + INT8 校准 + `Nsight` 性能剖析

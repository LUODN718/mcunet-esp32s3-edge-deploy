# MCUNet-in2 ESP32-S3 手动迁移框架

这个目录是一个独立的迁移练习工程，现有 `/Users/lljk/Desktop/MCUNet-ESP32` 工程不会被修改。

## 目标

- 芯片：ESP32-S3 N16R8
- CPU：240 MHz
- Flash：16 MB
- PSRAM：8 MB Octal
- 模型：MCUNet-in2 ImageNet INT8 TFLite
- 输入：`1×160×160×3`
- 输出：`1×1000`
- 推理引擎：TensorFlow Lite Micro 1.4.1

## 第一步，放入模型

把官方 `mcunet-256kb-1mb_imagenet.tflite` 放到：

```text
main/model/mcunet-256kb-1mb_imagenet.tflite
```

文件名必须和 `main/CMakeLists.txt` 中的 `EMBED_FILES` 一致。

当前放入的官方文件大小为 1,010,840 bytes，SHA-256 为
`38c5d0794fa40196cb5c8da4fc64b116a33f448f3db721458916b54b1e4a11fb`。

## 第二步，编译

在已经加载 ESP-IDF 5.4.4 的终端中执行：

```bash
cd /Users/lljk/Desktop/MCU_TinyML/MCUNet-in2-ESP32
idf.py set-target esp32s3
idf.py build
```

## 第三步，烧录

关闭 UI 对串口的占用，再执行：

```bash
idf.py -p /dev/cu.usbserial-XXXX flash monitor
```

## 串口练习协议

这个框架保留现有图像帧格式，方便复用发送脚本。

```text
PC → ESP: AA BB + 160×160×3 int8 bytes + uint16 little-endian XOR
ESP → PC: ASCII IN2 top1=... top5=... infer_ms=...\n
```

一帧图像数据是 76,800 字节，所以 UART 接收缓冲区设置为 128 KB。当前返回行是给手动调试使用的，尚未接入原来的二分类 UI。

## 第四步，发送一张图片

电脑端需要 Pillow 和 pyserial。发送脚本会自动缩放图片、转换 RGB、执行 `-128` 预处理并计算 XOR 校验。

```bash
python -m pip install pillow pyserial
python send_in2.py \
  --port /dev/cu.usbserial-XXXX \
  --image /path/to/image.jpg
```

预期返回类似下面的 ASCII 行：

```text
IN2 top1=... score=... top5=... infer_ms=...
```

## 需要手动确认的检查点

1. `input->type()` 是否为 `kTfLiteInt8`。
2. 输入维度是否为 `1×160×160×3`。
3. `input->params.scale` 和 `input->params.zero_point` 是否与 PC 端预处理一致。
4. `output->type()` 是否为 `kTfLiteInt8`，输出元素数量是否为 1000。
5. `interpreter.arena_used_bytes()` 是否小于 1024 KB。
6. 若 AllocateTensors 失败，先把 Arena 改成 1536 KB，再定位实际峰值。
7. 先用少量图片验证 Top-1，再接入 UI 和 ImageNet 标签。

## 相关位置

- 固件入口：`main/main.cc`
- 模型目录：`main/model/`
- Arena 配置：`main/Kconfig.projbuild`
- 构建配置：`main/CMakeLists.txt`
- 原 ESP32 VWW 工程：`/Users/lljk/Desktop/MCUNet-ESP32`

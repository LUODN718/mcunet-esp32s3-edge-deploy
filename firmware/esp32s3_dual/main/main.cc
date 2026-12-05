#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "camera_pins.h"
#include "driver/usb_serial_jtag.h"
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "img_converters.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

namespace {

constexpr int kUsbRxBufferBytes = 128 * 1024;
constexpr int kUsbTxBufferBytes = 64 * 1024;
constexpr int kMaxImageBytes = 160 * 160 * 3;  // 76,800 B

extern const uint8_t kIn2ModelStart[]
    asm("_binary_mcunet_256kb_1mb_imagenet_tflite_start");
extern const uint8_t kIn2ModelEnd[]
    asm("_binary_mcunet_256kb_1mb_imagenet_tflite_end");

extern const uint8_t kDcr2ModelStart[]
    asm("_binary_dcr2_path0_imagenet_tflite_start");
extern const uint8_t kDcr2ModelEnd[]
    asm("_binary_dcr2_path0_imagenet_tflite_end");

enum class ModelId : uint8_t {
  kDcr2 = 0,
  kIn2 = 1,
};

struct ModelMeta {
  ModelId id;
  const char* key;
  const char* name;
  const uint8_t* data_start;
  const uint8_t* data_end;
  int width;
  int height;
  int num_classes;
};

const ModelMeta kModels[2] = {
    {ModelId::kDcr2, "dcr2", "dcr2-path0", kDcr2ModelStart, kDcr2ModelEnd, 160, 160, 1000},
    {ModelId::kIn2, "in2", "mcunet-in2", kIn2ModelStart, kIn2ModelEnd, 160, 160, 1000},
};

// 全局共享状态 + 双核互斥锁（Mutex）
uint8_t* g_arena = nullptr;
size_t g_arena_bytes = 0;
tflite::MicroMutableOpResolver<6>* g_resolver = nullptr;
alignas(tflite::MicroInterpreter) uint8_t g_interp_storage[sizeof(tflite::MicroInterpreter)];
tflite::MicroInterpreter* g_interpreter = nullptr;
TfLiteTensor* g_input = nullptr;
TfLiteTensor* g_output = nullptr;
ModelId g_active_model = ModelId::kIn2;
bool g_camera_ready = false;

int8_t* g_rx_image = nullptr;
constexpr int kCamW = 640;
constexpr int kCamH = 480;
constexpr size_t kMaxAsyncJpgBytes = 64 * 1024;
uint8_t* g_async_jpg_buf = nullptr;      // Core 0 只拷 ~8KB 压缩 JPEG，零阻塞消除抽搐！
size_t g_async_jpg_len = 0;
int g_async_jpg_w = kCamW;
int g_async_jpg_h = kCamH;
uint8_t* g_decode_rgb888 = nullptr;      // VGA RGB888 解码缓冲（仅供 Core 1 使用，放在 PSRAM）

SemaphoreHandle_t g_uart_tx_mutex = nullptr;
SemaphoreHandle_t g_model_mutex = nullptr;
SemaphoreHandle_t g_infer_sem = nullptr;  // 唤醒 Core 1 推理任务的信号量

std::atomic<bool> g_stream_active{false};
std::atomic<bool> g_infer_busy{false};
std::atomic<ModelId> g_infer_buf_model{ModelId::kIn2};

const ModelMeta& CurrentMeta() {
  return kModels[static_cast<int>(g_active_model)];
}

// 线程安全的原生 USB OTG 发送：等待完整发完，不中途截断破坏 JPEG 帧
void SendBytesLocked(const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  int retries = 0;
  while (sent < len && retries < 20) {
    int n = usb_serial_jtag_write_bytes(ptr + sent, len - sent, pdMS_TO_TICKS(100));
    if (n > 0) {
      sent += static_cast<size_t>(n);
      retries = 0;
    } else {
      retries++;
    }
  }
}

void SendText(const char* text) {
  xSemaphoreTake(g_uart_tx_mutex, portMAX_DELAY);
  SendBytesLocked(text, strlen(text));
  xSemaphoreGive(g_uart_tx_mutex);
}

void SendJpegFrame(const uint8_t* jpg_buf, size_t jpg_len) {
  char hdr[48];
  snprintf(hdr, sizeof(hdr), "CAMJPG %u\n", static_cast<unsigned>(jpg_len));
  xSemaphoreTake(g_uart_tx_mutex, portMAX_DELAY);
  SendBytesLocked(hdr, strlen(hdr));
  SendBytesLocked(jpg_buf, jpg_len);
  xSemaphoreGive(g_uart_tx_mutex);
}

void InitSerial() {
  usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
  cfg.rx_buffer_size = kUsbRxBufferBytes;
  cfg.tx_buffer_size = kUsbTxBufferBytes;
  ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&cfg));
}

bool InitCamera() {
  camera_config_t cfg = {};
  cfg.pin_pwdn = CAM_PIN_PWDN;
  cfg.pin_reset = CAM_PIN_RESET;
  cfg.pin_xclk = CAM_PIN_XCLK;
  cfg.pin_sccb_sda = CAM_PIN_SIOD;
  cfg.pin_sccb_scl = CAM_PIN_SIOC;
  cfg.pin_d7 = CAM_PIN_D7;
  cfg.pin_d6 = CAM_PIN_D6;
  cfg.pin_d5 = CAM_PIN_D5;
  cfg.pin_d4 = CAM_PIN_D4;
  cfg.pin_d3 = CAM_PIN_D3;
  cfg.pin_d2 = CAM_PIN_D2;
  cfg.pin_d1 = CAM_PIN_D1;
  cfg.pin_d0 = CAM_PIN_D0;
  cfg.pin_vsync = CAM_PIN_VSYNC;
  cfg.pin_href = CAM_PIN_HREF;
  cfg.pin_pclk = CAM_PIN_PCLK;

  cfg.xclk_freq_hz = 20000000;
  cfg.ledc_timer = LEDC_TIMER_0;
  cfg.ledc_channel = LEDC_CHANNEL_0;
  cfg.pixel_format = PIXFORMAT_JPEG;
  cfg.frame_size = FRAMESIZE_VGA;         // 640x480 硬件全彩 JPEG 直出
  cfg.jpeg_quality = 12;                  // 兼顾高清锐度与稳定体积 (~8-12 KB/帧)
  cfg.fb_count = 3;
  cfg.fb_location = CAMERA_FB_IN_PSRAM;
  cfg.grab_mode = CAMERA_GRAB_LATEST;

  if (esp_camera_init(&cfg) != ESP_OK) {
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_hmirror(s, 1);                 // 面对镜头自然镜像
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_ae_level(s, 1);                // 室内略提亮
    s->set_gain_ctrl(s, 1);
    s->set_gainceiling(s, GAINCEILING_4X);
    s->set_sharpness(s, 1);
    s->set_contrast(s, 1);
    s->set_lenc(s, 1);
  }

  for (int i = 0; i < 2; ++i) {
    camera_fb_t* warm = esp_camera_fb_get();
    if (warm != nullptr) esp_camera_fb_return(warm);
    vTaskDelay(pdMS_TO_TICKS(50));
  }
  return true;
}

bool LoadModelLocked(ModelId id) {
  const ModelMeta& meta = kModels[static_cast<int>(id)];
  const tflite::Model* model = tflite::GetModel(meta.data_start);
  if (model == nullptr || model->version() != TFLITE_SCHEMA_VERSION) {
    return false;
  }

  if (g_interpreter != nullptr) {
    g_interpreter->~MicroInterpreter();
    g_interpreter = nullptr;
  }

  g_interpreter = new (g_interp_storage) tflite::MicroInterpreter(
      model, *g_resolver, g_arena, g_arena_bytes);

  if (g_interpreter->AllocateTensors() != kTfLiteOk) {
    return false;
  }

  TfLiteTensor* input = g_interpreter->input(0);
  TfLiteTensor* output = g_interpreter->output(0);
  if (input == nullptr || output == nullptr ||
      input->type != kTfLiteInt8 || output->type != kTfLiteInt8 ||
      input->dims->size != 4 || input->dims->data[1] != meta.height ||
      input->dims->data[2] != meta.width || input->dims->data[3] != 3 ||
      output->bytes != static_cast<size_t>(meta.num_classes)) {
    return false;
  }

  g_input = input;
  g_output = output;
  g_active_model = id;
  return true;
}

void SendDeviceInfo() {
  xSemaphoreTake(g_model_mutex, portMAX_DELAY);
  const ModelMeta& meta = CurrentMeta();
  const unsigned arena_kb = static_cast<unsigned>((g_interpreter->arena_used_bytes() + 1023) / 1024);
  xSemaphoreGive(g_model_mutex);

  char buf[220];
  snprintf(buf, sizeof(buf),
           "INFO board=ESP32-S3-N16R8 cpu_mhz=240 runtime=TFLM-ESP-NN-DualCore camera=%s\n",
           g_camera_ready ? "ready" : "none");
  SendText(buf);
  SendText("CAPS dual_model=dcr2,in2 esp_camera=1 async_stream=1 uart_img=1 switch_cmd=A55A02\n");
  snprintf(buf, sizeof(buf),
           "MODEL id=%s name=%s input=%dx%dx3 classes=%d model_bytes=%lu arena_used_kb=%u\n",
           meta.key, meta.name, meta.width, meta.height, meta.num_classes,
           static_cast<unsigned long>(meta.data_end - meta.data_start), arena_kb);
  SendText(buf);
}

void SendInferenceResult(ModelId model_id, int64_t elapsed_us, bool /*ascii_mode*/) {
  const uint16_t infer_ms = static_cast<uint16_t>(
      std::min<int64_t>(65535, elapsed_us / 1000));
  const ModelMeta& meta = kModels[static_cast<int>(model_id)];

  int best[5] = {-1, -1, -1, -1, -1};
  for (int c = 0; c < 1000; ++c) {
    const int8_t sc = g_output->data.int8[c];
    for (int slot = 0; slot < 5; ++slot) {
      if (best[slot] < 0 || sc > g_output->data.int8[best[slot]]) {
        for (int m = 4; m > slot; --m) best[m] = best[m - 1];
        best[slot] = c;
        break;
      }
    }
  }
  char line[240];
  snprintf(line, sizeof(line),
           "IN2 model=%s top1=%d score=%d top5=%d,%d,%d,%d,%d top5_scores=%d,%d,%d,%d,%d infer_ms=%u\n",
           meta.key,
           best[0], static_cast<int>(g_output->data.int8[best[0]]),
           best[0], best[1], best[2], best[3], best[4],
           static_cast<int>(g_output->data.int8[best[0]]),
           static_cast<int>(g_output->data.int8[best[1]]),
           static_cast<int>(g_output->data.int8[best[2]]),
           static_cast<int>(g_output->data.int8[best[3]]),
           static_cast<int>(g_output->data.int8[best[4]]),
           static_cast<unsigned>(infer_ms));
  SendText(line);
}

// 将硬件 JPEG 字节流解码为 RGB888 并中心裁剪缩放为 INT8(-128) 模型输入（运行在 Core 1，不阻塞视频流）
bool DecodeJpegBytesToInt8(const uint8_t* jpg_buf, size_t jpg_len, int src_w, int src_h,
                           int dst_w, int dst_h, int8_t* dst_int8) {
  if (!g_decode_rgb888 || jpg_buf == nullptr || jpg_len == 0) return false;
  if (!fmt2rgb888(jpg_buf, jpg_len, PIXFORMAT_JPEG, g_decode_rgb888)) {
    return false;
  }
  if (src_w <= 0) src_w = kCamW;
  if (src_h <= 0) src_h = kCamH;
  const int crop = std::min(src_w, src_h);
  const int x0 = (src_w - crop) / 2;
  const int y0 = (src_h - crop) / 2;

  // fmt2rgb888 输出 BGR888 字节序，转换为模型所需的 RGB INT8(-128)
  for (int y = 0; y < dst_h; ++y) {
    const int sy = y0 + (y * crop) / dst_h;
    for (int x = 0; x < dst_w; ++x) {
      const int sx = x0 + (x * crop) / dst_w;
      const int src_idx = (sy * src_w + sx) * 3;
      const uint8_t b = g_decode_rgb888[src_idx + 0];
      const uint8_t g = g_decode_rgb888[src_idx + 1];
      const uint8_t r = g_decode_rgb888[src_idx + 2];

      const int out_idx = (y * dst_w + x) * 3;
      dst_int8[out_idx + 0] = static_cast<int8_t>(static_cast<int>(r) - 128);
      dst_int8[out_idx + 1] = static_cast<int8_t>(static_cast<int>(g) - 128);
      dst_int8[out_idx + 2] = static_cast<int8_t>(static_cast<int>(b) - 128);
    }
  }
  return true;
}

// Core 1 独立 AI 推理任务：JPEG 解码 + TFLM 推理全在 Core 1 完成，Core 0 视频推流 100% 零抽搐！
void InferenceTask(void*) {
  while (true) {
    if (xSemaphoreTake(g_infer_sem, portMAX_DELAY) != pdTRUE) continue;

    xSemaphoreTake(g_model_mutex, portMAX_DELAY);
    const ModelId target = g_infer_buf_model.load();
    if (target == g_active_model && g_interpreter != nullptr && g_async_jpg_len > 0) {
      const ModelMeta& meta = CurrentMeta();
      if (DecodeJpegBytesToInt8(g_async_jpg_buf, g_async_jpg_len, g_async_jpg_w, g_async_jpg_h,
                                meta.width, meta.height, g_input->data.int8)) {
        const int64_t start_us = esp_timer_get_time();
        if (g_interpreter->Invoke() == kTfLiteOk) {
          SendInferenceResult(g_active_model, esp_timer_get_time() - start_us, true);
        }
      }
    }
    xSemaphoreGive(g_model_mutex);
    g_infer_busy.store(false);
  }
}

// Core 0 实时摄像头推流任务：仅做硬件 JPEG 透传与 8KB 内存拷贝，恒定 20-25 FPS 丝滑无卡顿
void StreamTask(void*) {
  while (true) {
    if (!g_stream_active.load() || !g_camera_ready) {
      vTaskDelay(pdMS_TO_TICKS(30));
      continue;
    }

    camera_fb_t* fb = esp_camera_fb_get();
    if (fb == nullptr) {
      vTaskDelay(pdMS_TO_TICKS(10));
      continue;
    }

    // 硬件直出 640x480 全彩 JPEG 直接通过原生 USB 发送
    if (fb->buf != nullptr && fb->len > 0) {
      SendJpegFrame(fb->buf, fb->len);
    }

    // 若 Core 1 空闲，只做一次 ~0.1ms 的 JPEG 拷贝，把耗时解码彻底甩给 Core 1！
    if (!g_infer_busy.load() && fb->buf != nullptr && fb->len > 0 && fb->len <= kMaxAsyncJpgBytes) {
      memcpy(g_async_jpg_buf, fb->buf, fb->len);
      g_async_jpg_len = fb->len;
      g_async_jpg_w = fb->width > 0 ? static_cast<int>(fb->width) : kCamW;
      g_async_jpg_h = fb->height > 0 ? static_cast<int>(fb->height) : kCamH;
      g_infer_buf_model.store(g_active_model);
      g_infer_busy.store(true);
      xSemaphoreGive(g_infer_sem);
    }

    esp_camera_fb_return(fb);
    // 轻量节拍：冲刺 22-25 FPS 同时保持 USB 零丢帧
    vTaskDelay(pdMS_TO_TICKS(12));
  }
}

void HandleSingleCameraCapture() {
  if (!g_camera_ready) {
    SendText("FAIL camera_not_initialized\n");
    return;
  }
  camera_fb_t* fb = esp_camera_fb_get();
  if (fb == nullptr) {
    SendText("FAIL cam_capture\n");
    return;
  }

  xSemaphoreTake(g_model_mutex, portMAX_DELAY);
  const ModelMeta& meta = CurrentMeta();
  if (fb->buf != nullptr && fb->len > 0) {
    SendJpegFrame(fb->buf, fb->len);
  }
  const bool ok_dec = DecodeJpegBytesToInt8(
      fb->buf, fb->len, fb->width, fb->height, meta.width, meta.height, g_input->data.int8);
  esp_camera_fb_return(fb);
  if (!ok_dec) {
    xSemaphoreGive(g_model_mutex);
    SendText("FAIL jpeg_decode\n");
    return;
  }

  const int64_t start_us = esp_timer_get_time();
  if (g_interpreter->Invoke() != kTfLiteOk) {
    xSemaphoreGive(g_model_mutex);
    SendText("FAIL invoke\n");
    return;
  }
  SendInferenceResult(g_active_model, esp_timer_get_time() - start_us, true);
  xSemaphoreGive(g_model_mutex);
}

void HandleUartImageInfer() {
  xSemaphoreTake(g_model_mutex, portMAX_DELAY);
  const ModelMeta& meta = CurrentMeta();
  memcpy(g_input->data.int8, g_rx_image, meta.width * meta.height * 3);
  const int64_t start_us = esp_timer_get_time();
  if (g_interpreter->Invoke() != kTfLiteOk) {
    xSemaphoreGive(g_model_mutex);
    SendText("FAIL invoke\n");
    return;
  }
  SendInferenceResult(g_active_model, esp_timer_get_time() - start_us, false);
  xSemaphoreGive(g_model_mutex);
}

void PollSerial() {
  enum class State {
    kIdle,
    kWaitAA_BB,
    kRecvImg,
    kRecvXorLo,
    kRecvXorHi,
    kWaitA5_5A,
    kWaitCmd,
    kWaitSwitchArg,
    kWaitStreamArg,
  };

  static State state = State::kIdle;
  static int img_index = 0;
  static int img_target = 0;
  static uint16_t calc_xor = 0;
  static uint16_t recv_xor = 0;
  static int64_t last_byte_us = 0;

  uint8_t byte = 0;
  if (usb_serial_jtag_read_bytes(&byte, 1, pdMS_TO_TICKS(15)) != 1) {
    if (state != State::kIdle && (esp_timer_get_time() - last_byte_us > 1500000)) {
      state = State::kIdle;
      img_index = 0;
    }
    return;
  }
  last_byte_us = esp_timer_get_time();

  switch (state) {
    case State::kIdle:
      if (byte == 0xAA) state = State::kWaitAA_BB;
      else if (byte == 0xA5) state = State::kWaitA5_5A;
      break;

    case State::kWaitAA_BB:
      if (byte == 0xBB) {
        g_stream_active.store(false);
        const ModelMeta& meta = CurrentMeta();
        img_target = meta.width * meta.height * 3;
        img_index = 0;
        calc_xor = 0;
        recv_xor = 0;
        state = State::kRecvImg;
      } else if (byte == 0xAA) {
        state = State::kWaitAA_BB;
      } else if (byte == 0xA5) {
        state = State::kWaitA5_5A;
      } else {
        state = State::kIdle;
      }
      break;

    case State::kRecvImg:
      g_rx_image[img_index++] = static_cast<int8_t>(byte);
      calc_xor ^= byte;
      if (img_index >= img_target) state = State::kRecvXorLo;
      break;

    case State::kRecvXorLo:
      recv_xor = byte;
      state = State::kRecvXorHi;
      break;

    case State::kRecvXorHi:
      recv_xor |= static_cast<uint16_t>(byte) << 8;
      state = State::kIdle;
      if (recv_xor != calc_xor) SendText("NACK checksum\n");
      else HandleUartImageInfer();
      break;

    case State::kWaitA5_5A:
      if (byte == 0x5A) state = State::kWaitCmd;
      else state = State::kIdle;
      break;

    case State::kWaitCmd:
      if (byte == 0x01) {
        state = State::kIdle;
        SendDeviceInfo();
      } else if (byte == 0x02) {
        state = State::kWaitSwitchArg;
      } else if (byte == 0x03) {
        state = State::kIdle;
        HandleSingleCameraCapture();
      } else if (byte == 0x05) {
        state = State::kWaitStreamArg;
      } else {
        state = State::kIdle;
      }
      break;

    case State::kWaitSwitchArg: {
      state = State::kIdle;
      ModelId target = (byte == 0x00) ? ModelId::kDcr2 : ModelId::kIn2;
      xSemaphoreTake(g_model_mutex, portMAX_DELAY);
      const bool ok = LoadModelLocked(target);
      const ModelMeta& meta = CurrentMeta();
      const unsigned arena_kb = ok ? static_cast<unsigned>((g_interpreter->arena_used_bytes() + 1023) / 1024) : 0;
      xSemaphoreGive(g_model_mutex);
      if (ok) {
        char msg[140];
        snprintf(msg, sizeof(msg), "SWITCH ok model=%s input=%dx%dx3 arena_used_kb=%u\n",
                 meta.key, meta.width, meta.height, arena_kb);
        SendText(msg);
      } else {
        SendText("SWITCH fail\n");
      }
      break;
    }

    case State::kWaitStreamArg:
      state = State::kIdle;
      if (byte == 0x01) {
        if (!g_camera_ready) {
          SendText("FAIL camera_not_initialized\n");
        } else {
          g_stream_active.store(true);
          SendText("STREAM on\n");
        }
      } else {
        g_stream_active.store(false);
        SendText("STREAM off\n");
      }
      break;
  }
}

}  // namespace

extern "C" void app_main() {
  esp_log_level_set("*", ESP_LOG_NONE);
  InitSerial();

  g_uart_tx_mutex = xSemaphoreCreateMutex();
  g_model_mutex = xSemaphoreCreateMutex();
  g_infer_sem = xSemaphoreCreateBinary();

  g_arena_bytes = CONFIG_MCUNET_IN2_TENSOR_ARENA_SIZE_KB * 1024;
  constexpr uint32_t psram_caps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;
  g_arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, g_arena_bytes, psram_caps));
  g_rx_image = static_cast<int8_t*>(heap_caps_malloc(kMaxImageBytes, psram_caps));
  g_async_jpg_buf = static_cast<uint8_t*>(heap_caps_malloc(kMaxAsyncJpgBytes, psram_caps));
  g_decode_rgb888 = static_cast<uint8_t*>(heap_caps_malloc(kCamW * kCamH * 3, psram_caps));
  if (!g_arena || !g_rx_image || !g_async_jpg_buf || !g_decode_rgb888) {
    SendText("FAIL psram_alloc\n");
    while (true) vTaskDelay(pdMS_TO_TICKS(1000));
  }

  static tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddAdd();
  resolver.AddPad();
  resolver.AddAveragePool2D();
  resolver.AddReshape();
  g_resolver = &resolver;

  g_camera_ready = InitCamera();
  if (!LoadModelLocked(ModelId::kIn2)) {
    SendText("FAIL load_in2\n");
    while (true) vTaskDelay(pdMS_TO_TICKS(1000));
  }

  // 启动双核任务：Core 1 专心跑 TFLM 推理，Core 0 负责流畅实时推流与串口控制！
  xTaskCreatePinnedToCore(InferenceTask, "tflm_infer", 8192, nullptr, 5, nullptr, 1);
  xTaskCreatePinnedToCore(StreamTask, "cam_stream", 6144, nullptr, 4, nullptr, 0);

  char ready[180];
  snprintf(ready, sizeof(ready),
           "READY dual_core active=in2 camera=%s arena_used_kb=%u\n",
           g_camera_ready ? "ready" : "none",
           static_cast<unsigned>((g_interpreter->arena_used_bytes() + 1023) / 1024));
  SendText(ready);

  while (true) {
    PollSerial();
  }
}

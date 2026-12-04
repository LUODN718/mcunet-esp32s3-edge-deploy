#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "camera_pins.h"
#include "driver/uart.h"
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

constexpr uart_port_t kUart = UART_NUM_0;
constexpr int kUartRxBufferBytes = 128 * 1024;
constexpr int kMaxImageBytes = 160 * 160 * 3;  // 76,800 B

extern const uint8_t kIn2ModelStart[]
    asm("_binary_mcunet_256kb_1mb_imagenet_tflite_start");
extern const uint8_t kIn2ModelEnd[]
    asm("_binary_mcunet_256kb_1mb_imagenet_tflite_end");

extern const uint8_t kVwwModelStart[]
    asm("_binary_mcunet_vww1_tflite_start");
extern const uint8_t kVwwModelEnd[]
    asm("_binary_mcunet_vww1_tflite_end");

enum class ModelId : uint8_t {
  kVww = 0,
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
    {ModelId::kVww, "vww", "mcunet-vww1", kVwwModelStart, kVwwModelEnd, 80, 80, 2},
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
int8_t* g_async_infer_buf = nullptr;     // Core 0 喂给 Core 1 的共享推理输入缓冲
constexpr int kPrevW = 200;
constexpr int kPrevH = 150;
uint8_t* g_preview_rgb565 = nullptr;     // 200x150 清晰高速预览缓冲（兼顾锐度与 ~10+ FPS）

SemaphoreHandle_t g_uart_tx_mutex = nullptr;
SemaphoreHandle_t g_model_mutex = nullptr;
SemaphoreHandle_t g_infer_sem = nullptr;  // 唤醒 Core 1 推理任务的信号量

std::atomic<bool> g_stream_active{false};
std::atomic<bool> g_infer_busy{false};
std::atomic<ModelId> g_infer_buf_model{ModelId::kIn2};

const ModelMeta& CurrentMeta() {
  return kModels[static_cast<int>(g_active_model)];
}

// 线程安全的串口发送：一整帧发完才放锁，彻底杜绝双核粘包
void SendBytesLocked(const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t sent = 0;
  while (sent < len) {
    int n = uart_write_bytes(kUart, ptr + sent, len - sent);
    if (n <= 0) break;
    sent += static_cast<size_t>(n);
  }
  uart_wait_tx_done(kUart, pdMS_TO_TICKS(2000));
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
  uart_config_t config = {};
  config.baud_rate = 460800;
  config.data_bits = UART_DATA_8_BITS;
  config.parity = UART_PARITY_DISABLE;
  config.stop_bits = UART_STOP_BITS_1;
  config.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
  config.source_clk = UART_SCLK_DEFAULT;
  uart_driver_delete(kUart);
  ESP_ERROR_CHECK(uart_driver_install(kUart, kUartRxBufferBytes, 0, 0, nullptr, 0));
  ESP_ERROR_CHECK(uart_param_config(kUart, &config));
  ESP_ERROR_CHECK(uart_set_pin(kUart, 43, 44, UART_PIN_NO_CHANGE, UART_PIN_NO_CHANGE));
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
  cfg.pixel_format = PIXFORMAT_RGB565;
  cfg.frame_size = FRAMESIZE_QVGA;  // 320x240 原生稳定采集
  cfg.jpeg_quality = 12;
  cfg.fb_count = 3;
  cfg.fb_location = CAMERA_FB_IN_PSRAM;
  cfg.grab_mode = CAMERA_GRAB_LATEST;

  if (esp_camera_init(&cfg) != ESP_OK) {
    return false;
  }

  sensor_t* s = esp_camera_sensor_get();
  if (s != nullptr) {
    s->set_whitebal(s, 1);
    s->set_awb_gain(s, 1);
    s->set_exposure_ctrl(s, 1);
    s->set_aec2(s, 1);
    s->set_gain_ctrl(s, 1);
    s->set_gainceiling(s, GAINCEILING_8X);  // 拉高最大增益以缩短快门，大幅减少室内拖影
    s->set_sharpness(s, 2);                 // 硬件锐化，减少模糊感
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
      output->dims->size != 2 || output->dims->data[1] != meta.num_classes) {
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
  SendText("CAPS dual_model=vww,in2 esp_camera=1 async_stream=1 uart_img=1 switch_cmd=A55A02\n");
  snprintf(buf, sizeof(buf),
           "MODEL id=%s name=%s input=%dx%dx3 classes=%d model_bytes=%lu arena_used_kb=%u\n",
           meta.key, meta.name, meta.width, meta.height, meta.num_classes,
           static_cast<unsigned long>(meta.data_end - meta.data_start), arena_kb);
  SendText(buf);
}

void SendInferenceResult(ModelId model_id, int64_t elapsed_us, bool ascii_vww) {
  const uint16_t infer_ms = static_cast<uint16_t>(
      std::min<int64_t>(65535, elapsed_us / 1000));

  if (model_id == ModelId::kVww) {
    const int ns = static_cast<int>(g_output->data.int8[0]);
    const int ps = static_cast<int>(g_output->data.int8[1]);
    if (ascii_vww) {
      // 摄像头/实时流模式统一用干净的 ASCII 行，绝不和 JPEG 二进制粘包！
      char line[128];
      snprintf(line, sizeof(line), "VWW person=%d no_person=%d infer_ms=%u\n",
               ps, ns, static_cast<unsigned>(infer_ms));
      SendText(line);
    } else {
      uint8_t resp[6];
      resp[0] = static_cast<uint8_t>(ns + 128);
      resp[1] = static_cast<uint8_t>(ps + 128);
      resp[2] = static_cast<uint8_t>(infer_ms & 0xFF);
      resp[3] = static_cast<uint8_t>((infer_ms >> 8) & 0xFF);
      resp[4] = 0xCC;
      resp[5] = 0xDD;
      xSemaphoreTake(g_uart_tx_mutex, portMAX_DELAY);
      SendBytesLocked(resp, sizeof(resp));
      xSemaphoreGive(g_uart_tx_mutex);
    }
    return;
  }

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
  char line[220];
  snprintf(line, sizeof(line),
           "IN2 top1=%d score=%d top5=%d,%d,%d,%d,%d top5_scores=%d,%d,%d,%d,%d infer_ms=%u\n",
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

// 从 QVGA RGB565 中心裁剪并缩放成 INT8(-128) 模型输入
void ConvertRgb565ToInt8(const camera_fb_t* fb, int dst_w, int dst_h, int8_t* dst_int8) {
  const int src_w = fb->width;
  const int src_h = fb->height;
  const int crop = std::min(src_w, src_h);
  const int x0 = (src_w - crop) / 2;
  const int y0 = (src_h - crop) / 2;
  const uint8_t* src = fb->buf;

  for (int y = 0; y < dst_h; ++y) {
    const int sy = y0 + (y * crop) / dst_h;
    for (int x = 0; x < dst_w; ++x) {
      const int sx = x0 + (x * crop) / dst_w;
      const int src_idx = (sy * src_w + sx) * 2;
      const uint8_t hi = src[src_idx];
      const uint8_t lo = src[src_idx + 1];
      const uint8_t r = hi & 0xF8;
      const uint8_t g = static_cast<uint8_t>(((hi & 0x07) << 5) | ((lo & 0xE0) >> 3));
      const uint8_t b = static_cast<uint8_t>((lo & 0x1F) << 3);

      const int out_idx = (y * dst_w + x) * 3;
      dst_int8[out_idx + 0] = static_cast<int8_t>(static_cast<int>(r) - 128);
      dst_int8[out_idx + 1] = static_cast<int8_t>(static_cast<int>(g) - 128);
      dst_int8[out_idx + 2] = static_cast<int8_t>(static_cast<int>(b) - 128);
    }
  }
}

// 将 QVGA(320x240) 缩放至 200x150 RGB565，兼顾清晰度与高 FPS 串口带宽
void DownsamplePreview(const camera_fb_t* fb, uint8_t* dst_rgb565) {
  const uint16_t* src = reinterpret_cast<const uint16_t*>(fb->buf);
  uint16_t* dst = reinterpret_cast<uint16_t*>(dst_rgb565);
  for (int y = 0; y < kPrevH; ++y) {
    const uint16_t* row = src + ((y * 240) / kPrevH) * 320;
    uint16_t* out = dst + y * kPrevW;
    for (int x = 0; x < kPrevW; ++x) {
      out[x] = row[(x * 320) / kPrevW];
    }
  }
}

// Core 1 独立 AI 推理任务：与 Core 0 摄像头推流完全并行，不阻塞画面！
void InferenceTask(void*) {
  while (true) {
    if (xSemaphoreTake(g_infer_sem, portMAX_DELAY) != pdTRUE) continue;

    xSemaphoreTake(g_model_mutex, portMAX_DELAY);
    const ModelId target = g_infer_buf_model.load();
    if (target == g_active_model && g_interpreter != nullptr) {
      const ModelMeta& meta = CurrentMeta();
      memcpy(g_input->data.int8, g_async_infer_buf, meta.width * meta.height * 3);
      const int64_t start_us = esp_timer_get_time();
      if (g_interpreter->Invoke() == kTfLiteOk) {
        SendInferenceResult(g_active_model, esp_timer_get_time() - start_us, true);
      }
    }
    xSemaphoreGive(g_model_mutex);
    g_infer_busy.store(false);
  }
}

// Core 0 实时摄像头推流任务：以 ~10 FPS 流畅推送画面，空闲时喂帧给 Core 1 推理
void StreamTask(void*) {
  while (true) {
    if (!g_stream_active.load() || !g_camera_ready) {
      vTaskDelay(pdMS_TO_TICKS(30));
      continue;
    }

    camera_fb_t* fb = esp_camera_fb_get();
    if (fb == nullptr) {
      vTaskDelay(pdMS_TO_TICKS(20));
      continue;
    }

    // 若 Core 1 当前空闲，立刻把本帧缩放喂给 Core 1 并唤醒推理（不阻塞推流！）
    if (!g_infer_busy.load()) {
      const ModelId mid = g_active_model;
      const ModelMeta& meta = kModels[static_cast<int>(mid)];
      ConvertRgb565ToInt8(fb, meta.width, meta.height, g_async_infer_buf);
      g_infer_buf_model.store(mid);
      g_infer_busy.store(true);
      xSemaphoreGive(g_infer_sem);
    }

    // 200x150 quality=65（锐利清晰，单帧 ~2.4KB，冲刺极限 FPS）
    DownsamplePreview(fb, g_preview_rgb565);
    esp_camera_fb_return(fb);

    uint8_t* jpg_buf = nullptr;
    size_t jpg_len = 0;
    if (fmt2jpg(g_preview_rgb565, kPrevW * kPrevH * 2, kPrevW, kPrevH,
                PIXFORMAT_RGB565, 65, &jpg_buf, &jpg_len) &&
        jpg_buf != nullptr && jpg_len > 0) {
      SendJpegFrame(jpg_buf, jpg_len);
      free(jpg_buf);
    }
    vTaskDelay(1);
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
  ConvertRgb565ToInt8(fb, meta.width, meta.height, g_input->data.int8);

  uint8_t* jpg_buf = nullptr;
  size_t jpg_len = 0;
  const bool ok_jpg = fmt2jpg(fb->buf, fb->len, fb->width, fb->height,
                              PIXFORMAT_RGB565, 65, &jpg_buf, &jpg_len);
  esp_camera_fb_return(fb);

  if (ok_jpg && jpg_buf != nullptr && jpg_len > 0) {
    SendJpegFrame(jpg_buf, jpg_len);
    free(jpg_buf);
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
  if (uart_read_bytes(kUart, &byte, 1, pdMS_TO_TICKS(15)) != 1) {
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
      ModelId target = (byte == 0x00) ? ModelId::kVww : ModelId::kIn2;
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
  g_async_infer_buf = static_cast<int8_t*>(heap_caps_malloc(kMaxImageBytes, psram_caps));
  g_preview_rgb565 = static_cast<uint8_t*>(heap_caps_malloc(kPrevW * kPrevH * 2, psram_caps));
  if (!g_arena || !g_rx_image || !g_async_infer_buf || !g_preview_rgb565) {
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

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>
#include "postprocess.hpp"
#include "preprocess.hpp"
#include "timer.hpp"

int main() {
    std::string model_name = "mcunet-in2";
    const int total_pixels = 160 * 160 * 3;
    std::vector<float> image(total_pixels, 128.0f);

    {
        ScopedTimer timer("MCUNet_160x160_Normalize");
        normalize_fp32(image);
    }

    std::vector<int8_t> q_image;
    {
        ScopedTimer timer("Quantize_INT8");
        q_image = quantize_to_int8(image, 1.0f / 128.0f, 0);
    }

    // 模拟 MCUNet-in2 输出的 1000 维 ImageNet logits，验证防溢出 Softmax + Top-5
    std::vector<float> fake_logits(1000, -1.0f);
    fake_logits[281] = 8.5f;  // tabby cat
    fake_logits[282] = 6.2f;  // tiger cat
    fake_logits[285] = 4.9f;  // Egyptian cat

    std::vector<TopKItem> top5;
    {
        ScopedTimer timer("Softmax_Top5");
        top5 = softmax_topk(fake_logits, 5);
    }

    std::cout << "Model: " << model_name << "\n";
    std::cout << "First FP32 pixel: " << image[0]
              << " | First INT8 pixel: " << static_cast<int>(q_image[0]) << "\n";
    std::cout << std::fixed << std::setprecision(4);
    for (size_t i = 0; i < top5.size(); ++i) {
        std::cout << "  Top-" << (i + 1) << " class #" << top5[i].class_id
                  << " prob=" << top5[i].score << "\n";
    }
    return 0;
}

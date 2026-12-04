#include "preprocess.hpp"

#include <algorithm>  // std::clamp（把数卡在上下限之间）
#include <cmath>      // std::round（四舍五入）

void normalize_fp32(std::vector<float>& img) {
    for (float& px : img) {
        px = (px / 255.0f - 0.5f) / 0.5f;
    }
}

std::vector<int8_t> quantize_to_int8(const std::vector<float>& image,
                                     float scale,
                                     int zero_point) {
    std::vector<int8_t> out(image.size());
    for (size_t i = 0; i < image.size(); ++i) {
        int q = static_cast<int>(std::round(image[i] / scale)) + zero_point;
        q = std::clamp(q, -128, 127);
        out[i] = static_cast<int8_t>(q);
    }
    return out;
}

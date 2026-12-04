#pragma once
#include<cstdint>
#include<vector>
// 浮点归一化：[0, 255] -> [-1.0, 1.0]
void normalize_fp32(std::vector<float>& image);

std::vector<int8_t> quantize_to_int8(const std::vector<float>& image,
    float scale, int zero_point);

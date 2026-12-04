#pragma once

#include <vector>

struct TopKItem {
    int class_id;
    float score;
};

// 对模型输出的 logits 做防溢出 Softmax 并返回概率最高的前 k 名
std::vector<TopKItem> softmax_topk(const std::vector<float>& logits, int k);

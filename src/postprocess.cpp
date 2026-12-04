#include "postprocess.hpp"

#include <algorithm>
#include <cmath>

std::vector<TopKItem> softmax_topk(const std::vector<float>& logits, int k) {
    if (logits.empty() || k <= 0) {
        return {};
    }

    const float max_val = *std::max_element(logits.begin(), logits.end());
    std::vector<TopKItem> items(logits.size());
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float e = std::exp(logits[i] - max_val);
        items[i] = {static_cast<int>(i), e};
        sum += e;
    }

    for (auto& item : items) {
        item.score /= sum;
    }

    std::sort(items.begin(), items.end(),
              [](const TopKItem& a, const TopKItem& b) {
                  return a.score > b.score;
              });

    if (static_cast<size_t>(k) < items.size()) {
        items.resize(k);
    }
    return items;
}

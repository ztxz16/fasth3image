#pragma once
#include <cstddef>
#include <string>

namespace fastllm::minimax_h3_image::detail {
// procRoot is injectable for CPU-only tests of host/container layouts.
size_t availableHostMemory(const std::string &procRoot = "/proc");
// Workspace plus any DiT weights not already included in the free-memory reading.
size_t textCacheReserve(size_t pendingBytes, size_t imageRows, size_t textRows, bool references);
} // namespace fastllm::minimax_h3_image::detail

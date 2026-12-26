// Adapted from FastLLM 78e13179 for standalone H3 Image.
#include "models/minimax_h3/runtime.h"
#include <cmath>
#include <filesystem>
#include <stdexcept>

namespace fastllm::minimax_h3 {
double validateGpuMemoryLimit(double gib) {
    if (!std::isfinite(gib) || gib < 0 || gib > 1048576)
        throw std::invalid_argument("gpu-memory-limit must be a finite GiB value between 0 and 1048576");
    if (gib != 0 && (gib - 1) * double(uint64_t(1) << 30) < 1)
        throw std::invalid_argument("gpu-memory-limit must exceed the 1 GiB CUDA/library reserve");
    return gib;
}
double validateHostMemoryLimit(double gib) {
    if (!std::isfinite(gib) || gib < 0 || gib > 1048576 || (gib > 0 && gib < 2))
        throw std::invalid_argument("host-memory-limit must be 0 or a finite GiB number of at least 2");
    return gib;
}
namespace {
double parseMemoryLimit(const std::string &value, const std::string &name) {
    size_t used = 0;
    double gib = 0;
    try {
        gib = std::stod(value, &used);
    } catch (const std::exception &) {
        throw std::invalid_argument(name + " must be a finite GiB number");
    }
    if (used != value.size()) throw std::invalid_argument(name + " must be a GiB number");
    return gib;
}
} // namespace
double parseGpuMemoryLimit(const std::string &value) {
    return validateGpuMemoryLimit(parseMemoryLimit(value, "gpu-memory-limit"));
}
double parseHostMemoryLimit(const std::string &value) {
    return validateHostMemoryLimit(parseMemoryLimit(value, "host-memory-limit"));
}
std::string componentWeights(const std::string &dir) {
    for (const char *name : {"diffusion_pytorch_model.safetensors", "model.safetensors"})
        if (std::filesystem::is_regular_file(dir + "/" + name))
            return dir + "/" + name;
    return dir;
}
Image prepareVisionImage(const Image &source, int videoFrames) {
    int h = source.height, w = source.width;
    int rh = std::max(32, int(std::nearbyint(h / 32.)) * 32);
    int rw = std::max(32, int(std::nearbyint(w / 32.)) * 32);
    int minPixels = videoFrames ? 4096 : 65536, maxPixels = videoFrames ? 25165824 : 16777216;
    int roundedFrames = videoFrames ? std::max(2, int(std::nearbyint(videoFrames / 2.)) * 2) : 1;
    int actualFrames = std::max(1, videoFrames);
    if (int64_t(roundedFrames) * rh * rw < minPixels) {
        double scale = std::sqrt(double(minPixels) / (double(actualFrames) * h * w));
        rh = int(std::ceil(h * scale / 32)) * 32;
        rw = int(std::ceil(w * scale / 32)) * 32;
    } else if (int64_t(roundedFrames) * rh * rw > maxPixels) {
        double scale = std::sqrt(double(actualFrames) * h * w / maxPixels);
        rh = int(std::floor(h / scale / 32)) * 32;
        rw = int(std::floor(w / scale / 32)) * 32;
    }
    return qwen_image::resizeImage(source, rw, rh, qwen_image::ImageResizeFilter::TorchBicubic, 16384);
}
std::vector<float> normalNoise(std::mt19937 &generator, size_t count) {
    // All H3 latent draws have at least 16 elements. The last incomplete block
    // consumes a fresh 16 uniforms and overwrites the final 16 output positions.
    if (count < 16)
        throw std::invalid_argument("H3 normal draw requires at least 16 values");
    auto uniform = [&] { return float(generator() & 0xffffff) * (1.f / 16777216.f); };
    std::vector<float> values(count);
    for (auto &v : values)
        v = uniform();
    auto transform = [](float *v) {
        for (int j = 0; j < 8; ++j) {
            float radius = std::sqrt(-2.f * std::log(1.f - v[j]));
            float angle = float(2.0 * M_PI) * v[j + 8];
            v[j] = radius * std::cos(angle);
            v[j + 8] = radius * std::sin(angle);
        }
    };
    for (size_t i = 0; i + 16 <= count; i += 16)
        transform(values.data() + i);
    if (count % 16) {
        for (size_t i = count - 16; i < count; ++i)
            values[i] = uniform();
        transform(values.data() + count - 16);
    }
    return values;
}
} // namespace fastllm::minimax_h3

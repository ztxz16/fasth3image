// Adapted from FastLLM 78e13179 for standalone H3 Image.
#pragma once
#include "models/hy_nomas/parallel.h"

#include "models/hy_nomas/runtime.h"
#include "models/qwen_image/runtime.h"
#include <array>
#include <functional>
#include <optional>

namespace fastllm {
namespace minimax_h3 {
using Tensor = nomas::Tensor;
using DType = nomas::DType;
using Weights = nomas::Weights;
using Trace = std::function<void(const std::string &, const Tensor &)>;

class Runtime : public nomas::Runtime {
  public:
    explicit Runtime(int device, bool fp32 = false)
        : Runtime(device, fp32 ? DType::FP32 : DType::BF16) {}
    // H3 sums rounded exponentials in FP32 and keeps LayerNorm affine separate.
    Runtime(int device, DType dtype, Numerics numerics = {false, false})
        : nomas::Runtime(device, dtype, numerics) {}
    Tensor rms(const Tensor &, const Tensor &weight, float eps, int width = 0);
    Tensor rmsModulateRows(const Tensor &, const Tensor &weight, float eps, const Tensor &table,
                           const Tensor &indices, int shift, int scale);
    Tensor stitchVideo(const std::vector<Tensor> &patches, int frames, int tileHeight, int tileWidth,
                       int height, int width, const std::vector<int> &ys, const std::vector<int> &xs);
    void copyVideoFrames(Tensor &out, const Tensor &clip, const Tensor *overlap, int framePixels, int start);
    std::vector<uint8_t> downloadVideoRGB(const Tensor &fp32Pixels);
    Tensor videoRms(const Tensor &fp32Input, const Tensor &fp32Weight);
    std::pair<Tensor, Tensor> videoQkNormRotary(const Tensor &q, const Tensor &k,
                                               const Tensor &cos, const Tensor &sin);
    // Preserve packed QKV for strided attention; V is left untouched.
    void videoQkvNormRotaryInPlace(Tensor &, const Tensor &cos, const Tensor &sin);
    Tensor gather(const Tensor &, const Tensor &indices);
    void scatter(Tensor &out, const Tensor &input, const Tensor &indices);
    Tensor rotary(const Tensor &, const Tensor &cos, const Tensor &sin, int headDim);
    std::pair<Tensor, Tensor> qkNormRotary(const Tensor &q, const Tensor &k, const Tensor &qWeight,
                                         const Tensor &kWeight, float eps, const Tensor &cos,
                                         const Tensor &sin, int headDim);
    // Unpack [token, head, Q/K/V, 128] into separate BF16 matrices. Apply optional RoPE to normalized Q/K.
    std::array<Tensor, 3> unpackHeadQkvNormRotary128(const Tensor &qkv, const Tensor &qWeight,
                                                     const Tensor &kWeight, float eps,
                                                     const Tensor *cos = nullptr, const Tensor *sin = nullptr);
    // BF16, 128-wide heads in [Q,K,V] rows. Null cos/sin normalizes refiner Q/K only.
    void qkvNormRotaryInPlace(Tensor &, const Tensor &qWeight, const Tensor &kWeight, float eps,
                              const Tensor *cos = nullptr, const Tensor *sin = nullptr);
    std::pair<Tensor, Tensor> ropeTable(const std::vector<float> &positions, int frequencies, float theta);
    Tensor timestepEmbedding(const std::vector<float> &times, int dimensions);
    Tensor selfAttention(const Tensor &q, const Tensor &k, const Tensor &v, int heads);
    Tensor conv1d(const Tensor &, const Tensor &weight, const Tensor *bias, int kernel, int stride = 1,
                  int padding = 0, int dilation = 1, bool transposed = false);
    Tensor weightNorm(const Tensor &weight, const Tensor &gain);
    Tensor transposeConvWeight(const Tensor &, int kernel);
    Tensor audioFilter(const Tensor &, const Tensor &filter, bool upsample);
    Tensor snake(const Tensor &, const Tensor &alpha, const Tensor &beta, bool logarithmic = true);
    Tensor poolAudioHeads(const Tensor &, int heads, int dimensions);
    Tensor affine(const Tensor &, float scale, float bias = 0, bool clamp = false);
    Tensor step(const Tensor &sample, const Tensor &velocity, float timestep, float sigma, float nextSigma);
    Tensor renoise(const Tensor &sample, const Tensor &velocity, const Tensor &noise,
                   float sigma, float nextSigma);
};

std::string componentWeights(const std::string &directory);
struct VideoTensor {
    int frames = 0, height = 0, width = 0, channels = 0;
    std::vector<float> values;
    VideoTensor() = default;
    VideoTensor(int t, int h, int w, int c)
        : frames(t), height(h), width(w), channels(c), values(size_t(t) * h * w * c) {}
};
using Image = qwen_image::Image;
struct VisionInput {
    Image first;
    std::optional<Image> second;
    int token = 151655;
};
class TextEncoder {
  public:
    TextEncoder(Runtime &, const std::string &directory, nomas::ParallelContext = {});
    Tensor encode(const std::vector<int> &, Trace trace = {});
    Tensor encodeVisual(const std::vector<int> &, const std::vector<VisionInput> &, Trace trace = {});
    void setLowMemory(bool enabled) { lowMemory_ = enabled; }
    void setMemoryPool(const std::shared_ptr<nomas::TensorPool> &p) { memoryPool_ = p; }
    void setHostMemoryBudget(const std::shared_ptr<nomas::HostMemoryBudget> &);
    // Retain immutable BF16 weights while leaving reserveBytes for other stages.
    // Without an explicit cap, use at most half the available memory.
    void cacheWeights(size_t reserveBytes, size_t maxBytes = 0);
    void unload(bool keepPackedCache = false) {
        weights_.clear(keepPackedCache);
        if (prefetchedWeights_)
            prefetchedWeights_->clear(keepPackedCache);
    }

  private:
    Runtime &rt_;
    Weights weights_;
    std::unique_ptr<Weights> prefetchedWeights_;
    bool cacheWarm_ = false;
    std::shared_ptr<nomas::TensorPool> memoryPool_;
    bool lowMemory_ = false;
    nomas::ParallelContext parallel_;
};
class VideoVAE {
  public:
    using TileRunner = std::function<std::vector<Tensor>(size_t, const std::function<Tensor(VideoVAE &,size_t)> &)>;
    VideoVAE(Runtime &compute, Runtime &fp32, const std::string &directory);
    void setLowMemory(bool enabled);
    void setHostMemoryBudget(const std::shared_ptr<nomas::HostMemoryBudget> &b) {
        weights_.setHostMemoryBudget(b); fullWeights_.setHostMemoryBudget(b);
    }
    // Optional independent-tile executor; each worker owns a separate VAE cache.
    void setTileRunner(TileRunner run, size_t workers = 1) {
        tileRunner_ = std::move(run);
        tileWorkers_ = workers ? workers : 1;
    }
    // ImageNet-normalized THWC pixels -> FP32 posterior moments (mean, log variance).
    Tensor encodeTile(const Tensor &, int frames, int height, int width, Trace trace = {});
    // Single-frame convolutions omit the two zero causal frames; batches never mix images.
    // Ampere+ uses TF32 products with FP32 accumulation; encodeTile retains FP32 math.
    Tensor encodeImageTiles(const Tensor &, int height, int width, int batch, Trace trace = {});
    VideoTensor encodeMoments(const VideoTensor &, std::function<void(int, int)> progress = {},
                              bool independentImages = false);
    Tensor decodeTile(const Tensor &, int frames, int height, int width, Trace trace = {});
    VideoTensor decode(const VideoTensor &, std::function<void(int, int)> progress = {});
    std::vector<uint8_t> decodeRGB(const VideoTensor &, std::function<void(int, int)> progress = {},
                                   std::function<void(std::vector<uint8_t>)> onFrames = {}, bool retainRGB = true);
    void unload() {
        weights_.clear();
        fullWeights_.clear();
        qkv_.clear();
        imageConvolutions_.clear();
        imageEncoder_.reset();
        rope_ = {};
        zero_ = {};
    }

  private:
    struct ImageEncoderState;
    std::shared_ptr<ImageEncoderState> imageEncoder_;
    Tensor encodeTiles(const Tensor &, int frames, int height, int width, bool independentImages, Trace);
    Tensor decodeTiles(const Tensor &, int frames, int height, int width, int batch, Trace trace = {});
    Tensor decodeClip(const VideoTensor &, std::function<void()> checkpoint = {});
    Tensor decodeDevice(const VideoTensor &, std::function<void(int, int)> progress,
                         std::function<void(const Tensor &)> onFrames = {});
    Runtime &rt_, &full_;
    Weights weights_, fullWeights_;
    std::unordered_map<std::string, Tensor> imageConvolutions_;
    std::vector<std::pair<Tensor, Tensor>> qkv_;
    std::array<int, 3> ropeShape_{};
    std::pair<Tensor, Tensor> rope_;
    Tensor zero_;
    TileRunner tileRunner_;
    size_t tileWorkers_ = 1;
    bool lowMemory_ = false;
};
DType parseVideoPrecision(const std::string &name, bool fp32 = false);
double validateGpuMemoryLimit(double gib);
double validateHostMemoryLimit(double gib);
double parseGpuMemoryLimit(const std::string &gib);
double parseHostMemoryLimit(const std::string &gib);
const char *precisionName(DType);
using Progress = std::function<void(const std::string &, int, int)>;
std::vector<float> normalNoise(std::mt19937 &, size_t count);
Image prepareVisionImage(const Image &, int videoFrames = 0);
} // namespace minimax_h3
} // namespace fastllm

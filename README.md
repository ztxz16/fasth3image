# FastH3Image

独立的 MiniMax-H3-Image 推理引擎。加载原始 BF16 目录，用 C++17、CUDA、cuBLAS 和六步 PDD 采样完成文生图和编辑。保留 FastLLM 的文本与视觉编码、DiT、VAE、种子、分片和多卡路径。只构建图片所需的依赖，运行时无需 FastLLM、Python、Torch、Diffusers 或 Node.js。FastPlugin 和 Fast Agent 在进程外使用 HTTP。

来源为 [FastLLM 78e13179](https://github.com/ztxz16/fastllm/tree/78e13179c21f34b5a4fd8f0cefb5c4a0bf692ef9)。这是基于已有数值实现的独立移植。见 [NOTICE](NOTICE) 和 [第三方声明](THIRD_PARTY.txt)。本仓库不分发模型。视频版 MiniMax-H3 和 Pika-H3-Flex 不能用作图片版检查点。

## 构建

Linux、CMake 3.24+、Ninja、CUDA Toolkit、支持所选计算路径的 NVIDIA GPU。多卡要安装 NCCL 开发包。CUDA 和编译器要支持目标 SM。示例为 RTX PRO 5000 Blackwell 和 CUDA 13.5。H20 将架构改成 90。可选安装 zlib 开发包加速 PNG 校验，JPEG/WebP 输入需要 ffmpeg 和 ffprobe。

```bash
export PATH=/usr/local/cuda/bin:$PATH
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j 6
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/dist"
```

构建目录中的服务从 `build/assets` 读取工作台，安装版从 `dist/share/fasth3image` 读取。迁移时保留 `bin` 和 `share` 的相对位置。可在安装后单独验证命令行、工作台、鉴权和历史任务恢复，不需要模型。

```bash
python3 test/test_cli.py dist/bin/fasth3image dist/bin/fasth3image-generate
python3 test/minimax_h3_image/test_server.py --binary dist/bin/fasth3image
```

可选 `-DH3_NATIVE=ON` 用当前 CPU 指令集优化编译。不要把这样的包直接发给不同指令集的工作站。CUDA 13 的 120 构建使用 120f。基础构建包含 BF16、GGUF 及通用量化后端。可通过 `-DH3_CUTLASS_DIR=/absolute/cutlass -DH3_SM120=ON` 构建 SM120 融合 FP8 和 NVFP4，另含 INT8 快速路径。量化文件需配套完整基座，当前验收以原始 BF16 权重为准。

## 运行

```bash
MODEL=/data/models/MiniMax-H3-Image
export CUDA_VISIBLE_DEVICES=2,3
./dist/bin/fasth3image --model "$MODEL" --devices 0,1 --parallel-mode sp \
  --host 127.0.0.1 --port 8009 --output ./h3-output
```

设备编号为进程可见的序号。模型在双卡上用序列并行，SP 每卡需要至少 60 GiB 可用显存。单卡时去掉 `--devices` 和 `--parallel-mode`，指定 `--device 0`。HTTP 的 `/health` 表示服务已初始化，首个任务才会实际加载主要权重。不要据此估计首张延迟。共享主机请加 `--api-key-file /absolute/path/to/key`，客户端发送 Bearer 令牌。工作台位于 [本机 /demo](http://127.0.0.1:8009/demo)，另有 [OpenAPI](tools/minimax_h3_image/openapi.json)。

```bash
curl -fsS http://127.0.0.1:8009/v1/plugin
curl -fsS http://127.0.0.1:8009/v1/images/jobs -H 'Content-Type: application/json' \
  -d '{"prompt":"A teal ceramic teapot on a walnut desk","size":"1024x1024","min_generation_area":1048576,"seed":7823}'
```

按响应 ID 查询 `GET /v1/images/jobs/{id}`，完成后取 `GET /v1/images/jobs/{id}/content`，取消用 `POST /v1/images/jobs/{id}/cancel`。同一任务接口也接受 multipart，字段为 prompt、image、size、seed 等。同步接口为 `/v1/images/generations` 和 `/v1/images/edits`。原生 API 默认最小生成画布为 2048²，较小图片会缩放。比较 1024² 速度时要明确设置 min_generation_area，核对任务的 canvas_size。

独立命令行一次出图，编辑时附加 `--image reference.png`。连续调用建议复用服务进程。

```bash
./dist/bin/fasth3image-generate --model "$MODEL" --devices 0,1 --parallel-mode sp \
  --width 1024 --height 1024 --min-generation-area 1048576 --seed 7823 \
  --prompt 'A teal ceramic teapot on a walnut desk' --output teapot.png
```

## 接入 FastPlugin

引擎的 [plugin.json](plugin.json) 在编译时嵌入 `GET /v1/plugin`。提供 `image.generate` 和 `image.edit` 两种能力。FastPlugin 负责发现、权限过滤、任务取消、交付和跨轮图片 ID。开发时可在相邻的 FastPlugin 仓库用 `examples/with-h3.mjs` 拉起受保护的服务。两边独立发布，更新清单后只重建引擎。

## 同机比较

在同一对卡上先后运行上游服务和本服务，保持相同模型目录、GPU、精度、并行策略和端口。两个进程使用不同的输出目录。脚本需要 Python 3 标准库和 nvidia-smi。默认端口 18731。所有工作负载都用真实图片，编辑共用上游生成的参考图。第 0 张单列，其余用中位数。统计从提交到下载的时间，包含轮询和 PNG 编码，不包含模型准备和 Agent 思考时间。

```bash
# 上游服务运行时
python3 bench/compare.py original --gpu 2,3 --runs 4
# 停上游，在同一端口和卡上启动独立服务后
python3 bench/compare.py standalone --gpu 2,3 --runs 4 --reference original
python3 bench/summarize.py original standalone
```

如果读盘很慢，可以在确认有足够内存和 tmpfs 配额后先运行 `python3 bench/stage.py "$MODEL" /dev/shm/my-h3-bf16 --workers 10`，两边都用这个新目录。脚本并行读取模型到一个全新目录，约占 126 GiB，不包含推理进程和系统的额外内存。用完应释放临时副本。该步骤仅用于隔离 I/O，不影响权重内容。

## 单卡 BF16 权重驻留

非分层流式运行时，第一张图完成后，服务根据 DiT、VAE 实际常驻空间和显存上限，给文本编码器分配可用的剩余显存。从第二个请求开始逐步保留原始 BF16 权重，换提示词和种子也可复用。最多保留 48 GiB。普通文生图至少为工作区预留 10 GiB，参考图编辑至少预留 20 GiB。大画布或长文本会进一步压缩缓存，预算变化时自动重建。

可用显存不足时仍逐层载入。部署时沿用 `--gpu-memory-limit` 和 `--host-memory-limit`，单位均为 GiB。比较两个版本时应固定相同预算，分别记录首张和缓存建立后的耗时。

## GPU 架构与验证

使用 CUDA 12.8 与 Ninja 可以在同一个 Linux 构建里包含六种架构的机器码。只需部署一款卡时，传入单个架构号即可。CUDA 13 工具链不再生成 SM70 机器码。

```bash
cmake -S . -B build-multi -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES='70-real;75-real;80-real;86-real;89-real;120-real'
cmake --build build-multi -j8
CUDA_VISIBLE_DEVICES=0,1 ctest --test-dir build-multi --output-on-failure
cmake --install build-multi --prefix "$PWD/dist"
```

- SM70/75 跑原始 BF16 权重时保留存储格式，矩阵乘采用带缩放的 FP16 和 FP32 累加，注意力按块计算。输出和 SM80+ 的原生 BF16 路径可能有数值差异。
- SM80/86/89/120 保留原生 BF16 路径。六架构覆盖指的是原始权重，不承诺所有量化格式。多卡需要匹配的 NCCL 库。换卡数可能改变浮点归约顺序。
- `-DFASTDIT_TEST_LEGACY=ON` 只用于在新卡验证兼容算子，不模拟旧卡的速度、显存和驱动。部署时保持关闭。生成包的编译参数记录在 `share/fasth3image/BUILD.txt`。
- 架构兼容不代表显存足够。启动前要分别核对 GPU 显存、主机内存和权重大小。本文性能数据来自 SM120，其他架构需要真机复测。

MiniMax-H3-Image 使用 `--devices 0,1` 开启双卡。在两张 RTX PRO 5000 72 GB 上，BF16、1024² 生成、最小面积 1048576，自动策略选中 SP。热跑中位数约 0.91 秒，显式 TP 约 0.96 秒。单卡可能从主机持续搬运权重。

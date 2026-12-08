# ReasonSplat

[English](./README.en.md) | 中文

ReasonSplat 是 **ReasonSplat 论文的开源实现**，面向匿名空间指代分割与开放词汇 3D 实例分割。项目在 3D Gaussian Splatting 表达的基础上，将任务拆分为以下阶段：

1. 使用多视角图像进行 Structure-from-Motion（SfM）和 3D Gaussian Splatting 优化；
2. 提取 SAM 掩码，并优化实例特征；
3. 对高斯实例特征进行聚类并计算语言 embedding；
4. 使用 VLM 构建场景物体目录，使用 SSG 关联 3D 实例与语义类别；
5. 使用 LLM 对空间指代描述进行推理，再通过 embedding 匹配和 3DGS 渲染得到目标掩码。

核心实现位于 [`reasonsplat/`](./reasonsplat)，空间推理相关代码位于 [`reasonsplat/reasoning/`](./reasonsplat/reasoning)。

> 本项目仅用于研究。第三方数据集、模型权重和代码遵循其各自的许可证与使用条款，不随本仓库分发。

## ReferDesc 获取

评测基准 ReferDesc 不随代码仓库分发，可通过以下网盘分享获取：

- 文件：`ReferDesc.zip`
- 百度网盘：[https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd](https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd)
- 提取码：`pubd`
- 谷歌网盘：[https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing](https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing)

详细的数据布局和评测命令见 [ReferDesc 评测基准](#referdesc-评测基准)。

## 方法框架与模型解耦

ReasonSplat 的方法框架与具体 VLM/LLM 实现解耦。其推理流程为：

1. 从多视角图像和 3D Gaussian 实例表示中获取场景候选实例；
2. 由 VLM 生成场景物体目录；
3. 通过 Scene Semantic Graph（SSG）建立语义类别与 3D 实例之间的对应关系；
4. 由 LLM 根据 `refer_desc` 中的空间关系推理目标类别；
5. 使用语言 embedding 匹配目标类别，并通过 3DGS 渲染得到最终分割掩码。

其中 VLM 和 LLM 是框架中可替换的语义感知与关系推理组件。当前实现支持 Kimi、Qwen/DashScope 和 DeepSeek 等 OpenAI-compatible 模型协议，并支持图片中列出的多模态/文本模型调用方式。更换具体模型或其服务提供方，只会在一定范围内影响物体目录完整性和空间关系推理质量，进而影响最终分割精度，不会改变 ReasonSplat 的方法框架、SSG 结构或基于 3DGS 的分割流程。后续可按需扩展其他模型协议，无需重新设计整体方法。

ReasonSplat 方法本身无需训练，其设计与贡献集中在推理阶段。需要训练的是前置部分，即开放词汇语义特征场与 3DGS 重建：本项目的这部分前置训练默认参考 [OpenSplat3D](https://github.com/VisualComputingInstitute/opensplat3d) 的开源实现，在此向 OpenSplat3D 的作者和贡献者致以诚挚感谢；该前置训练也可替换为其他类似的开放词汇分割/特征场训练方法，不影响 ReasonSplat 的推理框架。

## 环境配置

### 1. 基础环境

建议使用 Ubuntu 20.04/22.04、Python 3.11、CUDA 12.4 和可用的 NVIDIA GPU。CUDA Toolkit、`nvcc` 和与 CUDA 匹配的 PyTorch 是编译 Gaussian Splatting CUDA 扩展的必要条件。

安装系统依赖：

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git curl colmap
```

安装 [uv](https://docs.astral.sh/uv/)：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

确认 CUDA 环境。以下路径需要按实际安装位置修改：

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

如果在目标 GPU 上无法自动识别计算能力，可以显式指定架构，例如 RTX 3090/4090 使用 `8.6`/`8.9`：

```bash
export TORCH_CUDA_ARCH_LIST="8.6 8.9"
```

### 2. Python 与 CUDA 扩展

进入项目根目录后执行：

```bash
uv sync
uv sync --extra compile
```

`compile` 组会从上游仓库获取并编译以下第三方 CUDA 扩展：

- `diff-gaussian-rasterization`
- `simple-knn`
- `fused-ssim`
- `GroundingDINO`

此外，`segment-anything`、OpenAI CLIP、Open3D、cuML、Hugging Face Transformers 等 Python 依赖会由 `uv` 和 `pyproject.toml` 自动获取。仓库不包含 `.venv`、第三方源码快照或编译产物。

### 3. 第三方模型

模型权重不随仓库提供。默认目录结构如下：

```text
ckpts/
├── sam_vit_h_4b8939.pth
└── MasQCLIP/
    └── base_novel.pth
```

下载 SAM ViT-H：

```bash
mkdir -p ckpts/MasQCLIP
curl -L \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth \
  -o ckpts/sam_vit_h_4b8939.pth
```

下载 MasQCLIP：

```bash
uvx gdown 1_Sjlx37R4iDTBh78A15shiFZobE0oN_B \
  -O ckpts/MasQCLIP/base_novel.pth
```

MasQCLIP 默认从 `$WORKSPACE_PATH/ckpts/MasQCLIP/base_novel.pth` 加载。直接运行 Python 命令时，先设置：

```bash
export WORKSPACE_PATH="$(pwd)"
```

以下模型会在首次运行时通过代码或 Hugging Face 自动获取：

- CLIP `ViT-B-16`，预训练权重 `laion2b_s34b_b88k`；
- SigLIP `google/siglip-so400m-patch14-384`；
- GroundingDINO `ShilongLiu/GroundingDINO` 对应的 `groundingdino_swinb_cogcoor.pth`。

可以用 `HF_HOME` 指定 Hugging Face 缓存目录：

```bash
export HF_HOME=/path/to/huggingface-cache
```

### 4. VLM/LLM API

ReasonSplat 支持以下 OpenAI-compatible 服务：

| Provider | 环境变量 | 默认用途 |
| --- | --- | --- |
| Kimi | `KIMI_API_KEY` | VLM / LLM |
| Qwen / DashScope | `QWEN_API_KEY` 或 `DASHSCOPE_API_KEY` | VLM / LLM |
| DeepSeek | `DEEPSEEK_API_KEY` | LLM |

按需设置环境变量，不要把密钥写入源码、配置文件或提交到 Git：

```bash
export KIMI_API_KEY="your-kimi-key"
export QWEN_API_KEY="your-qwen-key"
export DEEPSEEK_API_KEY="your-deepseek-key"
```

检查程序能否读取到密钥（只输出变量名，不输出密钥内容）：

```bash
uv run python -c \
  "from reasonsplat.reasoning.provider import load_api_keys; print(sorted(load_api_keys()))"
```

不启用 `--use-llm` 时，评测使用指代描述或类别名的 embedding 匹配，不需要 API key。

## 数据准备

### 场景目录

单场景至少需要以下结构：

```text
{scene_path}/
├── input/                    # 原始图像；部分数据集使用 images/
├── sparse/0/                 # COLMAP 相机与稀疏点云，可由 SfM 生成
├── sam/                      # SAM 掩码，由预处理脚本生成
├── label/                    # 指代与评测标注
└── segmentations/            # 3D-OVS 真值掩码
```

支持的数据输入类型：

- COLMAP：`{scene_path}/sparse/0`；
- Nerfstudio：`{scene_path}/transforms.json`；
- Blender：`{scene_path}/transforms_train.json`。

对于仅有图像的自定义场景，将图像放在 `{scene_path}/input/`，然后运行 SfM：

```bash
uv run python reasonsplat/data/preprocessing/sfm.py "$SCENE_PATH"
```

如果已有 COLMAP 结果可跳过此步。随后提取 SAM 掩码：

```bash
uv run python reasonsplat/masks/extract_sam_masks.py \
  "$SCENE_PATH" --sort score
```

## 训练与特征提取

使用默认配置联合优化高斯、实例特征、聚类和语言 embedding：

```bash
uv run python reasonsplat/train.py \
  --config configs/lerf.yaml \
  model.source_path="$SCENE_PATH" \
  model.model_path="$OUTPUT_PATH"
```

也可以手动执行聚类和语言 embedding：

```bash
uv run python reasonsplat/cluster/hdbscan.py \
  "$RUN_DIR" --min-size 32 --min-samples 16

uv run python reasonsplat/language/embed.py \
  "$RUN_DIR" --lang-model masqclip --dynamic-ratio
```

常用单场景流水线脚本：

```bash
# 3D-OVS
SRC=/path/to/3d_ovs/sofa OUT_BASE=/path/to/outputs/3d_ovs \
  bash scripts/run_3d_ovs.sh all

# LERF-OVS
SRC=/path/to/lerf_ovs/figurines OUT_BASE=/path/to/outputs/lerf_ovs \
  bash scripts/run_lerf_ovs.sh all
```

训练结果目录包含 `point_cloud/`、`clustering/labels.npy`、`masqclip_embeddings.pth`、`config.yaml` 和 `cameras.json` 等文件。

交互式可视化：

```bash
uv run python demo.py "$RUN_DIR" \
  --cameras --language masqclip
```

## ReferDesc 评测基准

ReferDesc 是本项目使用的匿名空间指代分割评测基准，**不随代码仓库分发**。请通过以下网盘分享获取：

- 文件：`ReferDesc.zip`
- 百度网盘：[https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd](https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd)
- 提取码：`pubd`
- 谷歌网盘：[https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing](https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing)

下载后解压到独立的数据目录，并按脚本约定与场景数据对齐。

### 3D-OVS 标注布局

`reasonsplat/eval/eval_3d_ovs_spatial.py` 从训练配置中的 `model.source_path` 读取：

```text
{scene_path}/
├── input/ 或 images/
├── sparse/0/
├── label/
│   ├── frame_XXXX.json       # 每个 JSON 含 category 和 refer_desc
│   └── ...
└── segmentations/
    └── frame_XXXX/
        └── {category}.png    # 与 refer_desc 的 target category 对应
```

### LERF-OVS 标注布局

`reasonsplat/eval/eval_spatial_baseline.py` 从 `LERF_OVS_LABEL_PATH` 读取：

```text
{label_root}/
└── {scene_name}/
    ├── frame_XXXX.jpg
    └── frame_XXXX.json       # 含 bbox、segmentation 和 category
```

设置：

```bash
export LERF_OVS_LABEL_PATH=/path/to/lerf_ovs/label
```

如果解压后的目录层级与上述结构不同，请先移动或链接对应场景目录，不要修改评测 JSON 中的类别名和 `refer_desc`。

### 3D-OVS 推理评测

完整 ReasonSplat 流程需要 VLM 目录、SSG 和 LLM 空间推理：

```bash
uv run python reasonsplat/eval/eval_3d_ovs_spatial.py "$RUN_DIR" \
  --lang-model masqclip \
  --use-llm \
  --vlm-catalog \
  --vlm-provider kimi \
  --llm-provider deepseek \
  --ssg-min-gaussians 100 \
  --enable-spatial-relations
```

只评估 embedding 匹配基线时，不需要 API key：

```bash
uv run python reasonsplat/eval/eval_3d_ovs_spatial.py "$RUN_DIR" \
  --lang-model masqclip
```

### LERF-OVS 推理评测

```bash
LERF_OVS_LABEL_PATH=/path/to/lerf_ovs/label \
uv run python reasonsplat/eval/eval_spatial_baseline.py "$RUN_DIR" \
  --lang-model masqclip \
  --use-llm \
  --vlm-catalog \
  --vlm-provider qwen3.8-flash \
  --llm-provider qwen3.8-flash \
  --ssg-min-gaussians 100
```

使用两个 VLM 融合目录时增加 `--vlm-fusion`，并同时提供 `KIMI_API_KEY` 和 Qwen 密钥。

评测结果会写入对应运行目录的 `eval_results/`，包含逐类别 IoU、mIoU、Acc@0.25、Acc@0.5 和定位准确率等指标。

## 模型提示词

ReasonSplat 对 VLM 与 LLM 的调用只使用以下两条完整版提示词，均可直接在 `reasonsplat/reasoning/` 中修改。

### VLM：场景物体目录生成

`reasonsplat/reasoning/catalog.py` 中的 `VLM_CATALOG_PROMPT`。请求内容为多视图图像加该文本，输出逗号分隔的 CLIP 友好类别列表；下方的 `N` 为本次送入的图像张数：

```text
You are an object detection assistant. I will give you N different views of the same indoor scene. Synthesize all views and list every semantically meaningful foreground object.

Generate one short English category per object, suitable for CLIP text matching.

Rules:
- Deduplicate: list each object once across all views.
- For multiple similar instances that look different, add enough detail to
  distinguish them (e.g. "rubber duck with red hat", "rubber duck with
  black shoes").
- For a solo instance of a kind, keep it minimal: core noun with optional
  color prefix (e.g. "white sheep", "red apple").
- Stacked/touching objects of different categories must be listed separately:
  a plate with cookies → "plate, cookies".
- Ignore large furniture and background surfaces that are not the target
  of referential queries: tables, sofas, shelves, walls, floors, windows,
  and any humans.
- Output ONLY a comma-separated list — no numbering, no other text.

Objects:
```

### LLM：3D 空间推理

`reasonsplat/reasoning/spatial.py` 中 `llm_reason` 与 `llm_reason_multi` 使用的 `system_msg`。user 消息固定为 `{ssg_text}\n\nQuery: {refer_prompt}\n\nAnswer:`，其中 `ssg_text` 是场景物体的位置、包围盒与形状描述。

```text
You are a 3D spatial reasoning assistant.

I will give you a list of objects in a 3D scene with their spatial data. Each entry shows:
  - pos (x, y, z): centroid position in metres
  - bbox [xmin,xmax, ymin,ymax, zmin,zmax]: axis-aligned extent
  - shape: long / flat / round / irregular (from bbox proportions)

Your task: given a referential query (a natural language description that points to an object using spatial relationships, e.g. "the object between the plate and the bear"), determine which listed object is being described.

Use both the spatial data AND your common-sense understanding of the physical world. For example:
  - Objects with close centroids and similar height bands are likely on the same surface and near each other.
  - A small object directly above a larger one with aligned bbox is probably "on" or "on top of" it.
  - An object between two others in natural language doesn't require perfect collinearity — broad spatial intermediacy is enough.

Important:
  - The object list may be incomplete or use different wording than the query. Connect query terms to listed objects by semantic similarity, not exact string match (e.g. "mug" ≈ "cup", "sofa" ≈ "couch").
  - If the exact category isn't listed, pick the object whose spatial characteristics best fit the description.
  - If multiple objects are plausible, choose the most spatially consistent match.
  - Never say "not found" or "UNCLEAR". Always pick the best match.

Output ONLY the exact category name — no explanation, no punctuation, no other text.

Each query is independent.
```

## 项目结构

```text
reasonsplat/
├── configs/               # 训练配置
├── reasonsplat/
│   ├── cluster/           # 高斯实例聚类
│   ├── data/              # 数据读取与预处理
│   ├── eval/              # ReferDesc、LERF 等评测
│   ├── language/          # CLIP / SigLIP / MasQCLIP
│   ├── losses/            # 训练损失
│   ├── masks/             # SAM 掩码提取
│   ├── reasoning/         # VLM、SSG、LLM 空间推理
│   ├── scene/             # 相机与场景表示
│   └── utils/             # 通用工具
└── scripts/               # 可复用的单场景/数据集流水线脚本
```

## 许可证

本项目沿用 [Gaussian-Splatting License](./LICENSE)，仅允许非商业研究和评测用途。使用数据集、模型权重或第三方依赖前，请分别确认其许可证和访问条款。

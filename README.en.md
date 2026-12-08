# ReasonSplat

English | [中文](./README.md)

ReasonSplat is the **open-source implementation of the ReasonSplat paper**, targeting anonymous spatial referring segmentation and open-vocabulary 3D instance segmentation. Built on a 3D Gaussian Splatting representation, the task is decomposed into the following stages:

1. Structure-from-Motion (SfM) and 3D Gaussian Splatting optimization from multi-view images;
2. SAM mask extraction and instance feature optimization;
3. Clustering of Gaussian instance features and computation of language embeddings;
4. Scene object catalog construction with a VLM, and association of 3D instances with semantic categories via an SSG;
5. LLM reasoning over spatial referring descriptions, followed by embedding matching and 3DGS rendering to produce the target mask.

The core implementation lives in [`reasonsplat/`](./reasonsplat); the spatial reasoning code is in [`reasonsplat/reasoning/`](./reasonsplat/reasoning).

> This project is intended for research only. Third-party datasets, model weights, and code are governed by their respective licenses and terms of use, and are not distributed with this repository.

## Obtaining ReferDesc

The ReferDesc evaluation benchmark is not distributed with this code repository. It can be obtained from the following cloud drive share:

- File: `ReferDesc.zip`
- Baidu Netdisk: [https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd](https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd)
- Access code: `pubd`
- Google Drive: [https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing](https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing)

For the detailed data layout and evaluation commands, see [ReferDesc Benchmark](#referdesc-benchmark).

## Decoupling of the Method Framework from Models

The ReasonSplat framework is decoupled from any specific VLM/LLM implementation. Its inference pipeline is:

1. Obtain candidate scene instances from multi-view images and the 3D Gaussian instance representation;
2. Generate a scene object catalog with a VLM;
3. Establish correspondences between semantic categories and 3D instances through a Scene Semantic Graph (SSG);
4. Let the LLM reason about the target category from the spatial relations in `refer_desc`;
5. Match the target category via language embeddings and obtain the final segmentation mask through 3DGS rendering.

The VLM and LLM are replaceable semantic perception and relational reasoning components of the framework. The current implementation supports OpenAI-compatible model protocols such as Kimi, Qwen/DashScope, and DeepSeek, including the multimodal and text-only model invocation styles shown in the figure. Swapping a specific model or service provider only affects object catalog completeness and spatial relation reasoning quality within a limited range — and hence final segmentation accuracy — without changing the ReasonSplat framework, the SSG structure, or the 3DGS-based segmentation pipeline. Additional model protocols can be added as needed without redesigning the overall method.

The ReasonSplat method itself requires no training; its design and contributions are concentrated in the inference stage. Training is only required for the upstream stage, i.e. the open-vocabulary semantic feature field and 3DGS reconstruction. By default, this project's upstream training draws on the open-source implementation of [OpenSplat3D](https://github.com/VisualComputingInstitute/opensplat3d), and we sincerely thank the authors and contributors of OpenSplat3D; this upstream training can also be replaced by other similar open-vocabulary segmentation / feature-field training methods without affecting the ReasonSplat inference framework.

## Environment Setup

### 1. Base Environment

Ubuntu 20.04/22.04, Python 3.11, CUDA 12.4, and an available NVIDIA GPU are recommended. The CUDA Toolkit, `nvcc`, and a CUDA-matched PyTorch are required to compile the Gaussian Splatting CUDA extensions.

Install the system dependencies:

```bash
sudo apt update
sudo apt install -y build-essential cmake ninja-build git curl colmap
```

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Confirm the CUDA environment. Adjust the following paths to your actual installation:

```bash
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
```

If the compute capability cannot be detected automatically on the target GPU, specify the architecture explicitly — for example, `8.6`/`8.9` for RTX 3090/4090:

```bash
export TORCH_CUDA_ARCH_LIST="8.6 8.9"
```

### 2. Python and CUDA Extensions

From the project root, run:

```bash
uv sync
uv sync --extra compile
```

The `compile` group fetches and compiles the following third-party CUDA extensions from their upstream repositories:

- `diff-gaussian-rasterization`
- `simple-knn`
- `fused-ssim`
- `GroundingDINO`

In addition, Python dependencies such as `segment-anything`, OpenAI CLIP, Open3D, cuML, and Hugging Face Transformers are fetched automatically by `uv` and `pyproject.toml`. The repository contains no `.venv`, third-party source snapshots, or build artifacts.

### 3. Third-Party Models

Model weights are not provided with the repository. The default directory layout is:

```text
ckpts/
├── sam_vit_h_4b8939.pth
└── MasQCLIP/
    └── base_novel.pth
```

Download SAM ViT-H:

```bash
mkdir -p ckpts/MasQCLIP
curl -L \
  https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth \
  -o ckpts/sam_vit_h_4b8939.pth
```

Download MasQCLIP:

```bash
uvx gdown 1_Sjlx37R4iDTBh78A15shiFZobE0oN_B \
  -O ckpts/MasQCLIP/base_novel.pth
```

MasQCLIP is loaded from `$WORKSPACE_PATH/ckpts/MasQCLIP/base_novel.pth` by default. Before running Python commands directly, set:

```bash
export WORKSPACE_PATH="$(pwd)"
```

The following models are fetched automatically on first run, either in code or from Hugging Face:

- CLIP `ViT-B-16` with pretrained weights `laion2b_s34b_b88k`;
- SigLIP `google/siglip-so400m-patch14-384`;
- `groundingdino_swinb_cogcoor.pth` for GroundingDINO `ShilongLiu/GroundingDINO`.

You can point the Hugging Face cache elsewhere with `HF_HOME`:

```bash
export HF_HOME=/path/to/huggingface-cache
```

### 4. VLM/LLM APIs

ReasonSplat supports the following OpenAI-compatible services:

| Provider | Environment variable | Default use |
| --- | --- | --- |
| Kimi | `KIMI_API_KEY` | VLM / LLM |
| Qwen / DashScope | `QWEN_API_KEY` or `DASHSCOPE_API_KEY` | VLM / LLM |
| DeepSeek | `DEEPSEEK_API_KEY` | LLM |

Set the environment variables as needed. Never write keys into source code, configuration files, or Git:

```bash
export KIMI_API_KEY="your-kimi-key"
export QWEN_API_KEY="your-qwen-key"
export DEEPSEEK_API_KEY="your-deepseek-key"
```

Check whether the program can read the keys (only variable names are printed, never key contents):

```bash
uv run python -c \
  "from reasonsplat.reasoning.provider import load_api_keys; print(sorted(load_api_keys()))"
```

Without `--use-llm`, evaluation uses embedding matching against the referring description or category name and requires no API key.

## Data Preparation

### Scene Directory

A single scene requires at least the following structure:

```text
{scene_path}/
├── input/                    # original images; some datasets use images/
├── sparse/0/                 # COLMAP cameras and sparse point cloud, can be produced by SfM
├── sam/                      # SAM masks, produced by the preprocessing script
├── label/                    # referring and evaluation annotations
└── segmentations/            # 3D-OVS ground-truth masks
```

Supported data input types:

- COLMAP: `{scene_path}/sparse/0`;
- Nerfstudio: `{scene_path}/transforms.json`;
- Blender: `{scene_path}/transforms_train.json`.

For a custom scene with only images, place the images in `{scene_path}/input/` and run SfM:

```bash
uv run python reasonsplat/data/preprocessing/sfm.py "$SCENE_PATH"
```

Skip this step if COLMAP results already exist. Then extract SAM masks:

```bash
uv run python reasonsplat/masks/extract_sam_masks.py \
  "$SCENE_PATH" --sort score
```

## Training and Feature Extraction

Jointly optimize Gaussians, instance features, clustering, and language embeddings with the default configuration:

```bash
uv run python reasonsplat/train.py \
  --config configs/lerf.yaml \
  model.source_path="$SCENE_PATH" \
  model.model_path="$OUTPUT_PATH"
```

Clustering and language embedding can also be run manually:

```bash
uv run python reasonsplat/cluster/hdbscan.py \
  "$RUN_DIR" --min-size 32 --min-samples 16

uv run python reasonsplat/language/embed.py \
  "$RUN_DIR" --lang-model masqclip --dynamic-ratio
```

Common single-scene pipeline scripts:

```bash
# 3D-OVS
SRC=/path/to/3d_ovs/sofa OUT_BASE=/path/to/outputs/3d_ovs \
  bash scripts/run_3d_ovs.sh all

# LERF-OVS
SRC=/path/to/lerf_ovs/figurines OUT_BASE=/path/to/outputs/lerf_ovs \
  bash scripts/run_lerf_ovs.sh all
```

A training output directory contains `point_cloud/`, `clustering/labels.npy`, `masqclip_embeddings.pth`, `config.yaml`, `cameras.json`, and similar files.

Interactive visualization:

```bash
uv run python demo.py "$RUN_DIR" \
  --cameras --language masqclip
```

## ReferDesc Benchmark

ReferDesc is the anonymous spatial referring segmentation benchmark used in this project and is **not distributed with the code repository**. Please obtain it from the following cloud drive share:

- File: `ReferDesc.zip`
- Baidu Netdisk: [https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd](https://pan.baidu.com/s/1xYIunwa8rBrZMsk3p8Zekg?pwd=pubd)
- Access code: `pubd`
- Google Drive: [https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing](https://drive.google.com/file/d/1jaVqZyySl15WvEnZUVmVkxH9zmRLvepu/view?usp=sharing)

After downloading, extract it to a separate data directory and align it with the scene data as required by the scripts.

### 3D-OVS Annotation Layout

`reasonsplat/eval/eval_3d_ovs_spatial.py` reads from `model.source_path` in the training configuration:

```text
{scene_path}/
├── input/ or images/
├── sparse/0/
├── label/
│   ├── frame_XXXX.json       # each JSON contains category and refer_desc
│   └── ...
└── segmentations/
    └── frame_XXXX/
        └── {category}.png    # corresponds to the target category of refer_desc
```

### LERF-OVS Annotation Layout

`reasonsplat/eval/eval_spatial_baseline.py` reads from `LERF_OVS_LABEL_PATH`:

```text
{label_root}/
└── {scene_name}/
    ├── frame_XXXX.jpg
    └── frame_XXXX.json       # contains bbox, segmentation, and category
```

Set:

```bash
export LERF_OVS_LABEL_PATH=/path/to/lerf_ovs/label
```

If the extracted directory hierarchy differs from the structure above, move or link the corresponding scene directories first; do not modify the category names and `refer_desc` in the evaluation JSON files.

### 3D-OVS Inference Evaluation

The complete ReasonSplat pipeline requires a VLM catalog, the SSG, and LLM spatial reasoning:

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

To evaluate only the embedding-matching baseline, no API key is required:

```bash
uv run python reasonsplat/eval/eval_3d_ovs_spatial.py "$RUN_DIR" \
  --lang-model masqclip
```

### LERF-OVS Inference Evaluation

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

To fuse catalogs from two VLMs, add `--vlm-fusion` and provide both `KIMI_API_KEY` and a Qwen key.

Evaluation results are written to `eval_results/` in the corresponding run directory, including per-category IoU, mIoU, Acc@0.25, Acc@0.5, and localization accuracy.

## Model Prompts

ReasonSplat calls the VLM and the LLM with only the two full-version prompts below; both are edited directly in `reasonsplat/reasoning/`.

### VLM: scene object catalog

`VLM_CATALOG_PROMPT` in `reasonsplat/reasoning/catalog.py`. One request carries the multi-view images plus this text and returns a comma-separated list of CLIP-friendly categories; `N` below is the number of images sent:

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

### LLM: 3D spatial reasoning

The `system_msg` used by `llm_reason` and `llm_reason_multi` in `reasonsplat/reasoning/spatial.py`. The user message is always `{ssg_text}\n\nQuery: {refer_prompt}\n\nAnswer:`, where `ssg_text` lists each scene object's position, bounding box and shape.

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

## Project Structure

```text
reasonsplat/
├── configs/               # training configurations
├── reasonsplat/
│   ├── cluster/           # Gaussian instance clustering
│   ├── data/              # data loading and preprocessing
│   ├── eval/              # ReferDesc, LERF, and other evaluations
│   ├── language/          # CLIP / SigLIP / MasQCLIP
│   ├── losses/            # training losses
│   ├── masks/             # SAM mask extraction
│   ├── reasoning/         # VLM, SSG, and LLM spatial reasoning
│   ├── scene/             # cameras and scene representation
│   └── utils/             # general utilities
└── scripts/               # reusable single-scene / dataset pipeline scripts
```

## License

This project follows the [Gaussian-Splatting License](./LICENSE), which permits non-commercial research and evaluation use only. Before using any dataset, model weight, or third-party dependency, please verify its license and access terms separately.

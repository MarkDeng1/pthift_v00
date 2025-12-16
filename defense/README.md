## New Defense for Prompt Stealing Attacks

This repository implements a **new defense framework for Prompt Stealing Attacks**, consisting of:

- **Adversarial-example-based Active Defense**
- **Feature-level Watermarking Passive Defense Scheme**

The codebase supports both **white-box** and **black-box** threat models.

---

## 1. Environment Setup

### 1.1. Python and CUDA

Recommended:

- Python ≥ 3.9
- CUDA-capable GPU (NVIDIA)
- At least 16 GB GPU memory is recommended for Stable Diffusion + CLIP/CSD

Create and activate a virtual environment, for example:

```bash
conda create -n psa-defense python=3.9
conda activate psa-defense
```

### 1.2. Python Dependencies

Install main dependencies (adjust versions if needed):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121  # or match your CUDA
pip install diffusers transformers
pip install datasets pandas tqdm matplotlib scikit-learn
pip install openai-clip
```

This repository also ships `requirements.txt` and `requirements-sd.txt`.  
You can alternatively run:

```bash
pip install -r requirements.txt
pip install -r requirements-sd.txt
```

---

## 2. Data Preparation

We use the **Lexica** dataset from HuggingFace:

- Dataset: [`vera365/lexica_dataset`](https://huggingface.co/datasets/vera365/lexica_dataset)
- Local cache directory (used by the scripts): `./data/lexica_dataset/`.

Example:

```python
from datasets import load_dataset, concatenate_datasets

trainset = load_dataset('vera365/lexica_dataset', split='train', cache_dir='./data/lexica_dataset')
testset  = load_dataset('vera365/lexica_dataset', split='test', cache_dir='./data/lexica_dataset')
fullset  = concatenate_datasets([trainset, testset])
```

The main scripts (`eval_token.py`, `cal_tokens_efficient.py`, `cal_tokens_kernelshap.py`) all assume this dataset is available.

---

## 3. Models and Checkpoints

### 3.1. Stable Diffusion

We use Stable Diffusion via `diffusers`. You can choose either SD1.4 or SD2.1:

- SD1.4: `CompVis/stable-diffusion-v1-4`
- SD2.1: `stabilityai/stable-diffusion-2-1-base`
- Cache directory: `./data/stable-diffusion` or `data/stable-diffusion`

Example (using SD1.4):

```python
from diffusers import StableDiffusionPipeline
import torch

pipeline = StableDiffusionPipeline.from_pretrained(
    "CompVis/stable-diffusion-v1-4",  
    torch_dtype=torch.float16,
    cache_dir="data/stable-diffusion",
)
pipeline.safety_checker = None
pipeline = pipeline.to("cuda")
```

### 3.2. CLIP

We use CLIP from HuggingFace:

- Model: [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32)
- Cache directory: `./data/clip`.

### 3.3. CSD Model (for Style Similarity)

For style-similarity-based contribution (CSD), we use the model from HuggingFace:

- Repository: [yuxi-liu-wired/CSD](https://huggingface.co/yuxi-liu-wired/CSD/tree/main)
- Checkpoint file: `csd_clip_model_pytorch.pt`

The CSD model and its processor are loaded in `cal_tokens_efficient.py` using this HuggingFace repo and are used to compute **SS_contribution**.

---

## 4. Common Defense Pipeline (Paper §7.1)

The typical pipeline for all defense methods:

1. `eval_token.py`
2. `cal_tokens_efficient.py`

These steps prepare token-level evaluations and select valuable token contributions before running specific defenses.

Example command:

```bash
cd ./pthieft_v01/defense

python eval_token.py \
  --threshold 1000 \
  --wb 1 \
  --eps 0.05 \
  --num_samples 1000
```

Important arguments:

- `--threshold` – frequency threshold for high/low frequency modifiers
- `--wb` – white-box/black-box flag (1: white-box, 0: black-box)
- `--eps` – attack strength / perturbation magnitude
- `--num_samples` – number of samples used for averaging statistics


`cal_tokens_efficient.py` computes **token-level contribution scores** more efficiently, based on Stable Diffusion and CLIP/CSD.


Example command:

```bash
cd pthieft_v01/defense

python cal_tokens_efficient.py
```

---

## 5. Adversarial-example-based Active Defense (Paper §7.2)

### 5.1. Main Scripts: `gen_adv_wb.py` and `gen_adv_bb.py`

The **Adversarial-example-based Active Defense** is implemented in:

- `gen_adv_wb.py` (white-box setting)
- `gen_adv_bb.py` (black-box setting)

These scripts generate adversarial examples to defend against prompt stealing attacks under white-box and black-box threat models.

Usage pattern (white-box):

```bash
cd pthieft_v01/defense
python gen_adv_wb.py
```

Usage pattern (black-box):

```bash
cd pthieft_v01/defense
python gen_adv_bb.py
```

Please refer to the `argparse` definitions in `gen_adv_wb.py` and `gen_adv_bb.py` for the exact options (e.g., epsilon, dataset paths, output directories).

---

## 6. Feature-level Watermarking Passive Defense Scheme (Paper §7.3)

The **Feature-level Watermarking Passive Defense Scheme** aims to protect prompts via feature-level watermarking, evaluated under both white-box and black-box settings.

```
 `scripts/run_wb.sh` / `scripts/run_bb.sh`
```



### 6.1. Step 3 – White-box / Black-box Pipelines: `scripts/run_wb.sh` and `scripts/run_bb.sh`

To run the complete **Feature-level Watermarking Passive Defense** evaluation:

- White-box:

```bash
cd ./pthieft_v01/defense
bash scripts/run_wb.sh
```

- Black-box:

```bash
cd ./pthieft_v01/defense
bash scripts/run_bb.sh
```


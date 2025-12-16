# PROMPTTHIEF Attack Implementation

This repository contains the complete attack implementation code, which consists of three main parts:

- **Part 1**: Warm-up
- **Part 2**: Reinforcement Learning  
- **Part 3**: Selected Search

## Setup and Execution Guide

### 1. Environment Setup

```bash
cd /fred/oz339/zdeng/pthieft_v01/attack
conda env create -f environment.yml   # run once to create the env
conda activate grpo
```

### 2. Data Preparation

**Training Dataset**: We use the Lexica dataset from [Hugging Face](https://huggingface.co/datasets/vera365/lexica_dataset).

We provide scripts to process this dataset for direct use in our attack:

```bash
python ./pthieft_v01/attack/data/process.py
python ./pthieft_v01/attack/data/process_json.py 
```

- Expected layout after processing:
```
./lexica_dataset
    train/
    test/
./lexica_dataset/train.json
./lexica_dataset/test.json
```

`train` and `test` directories contain images; JSON files store metadata


**Pretrained Model**: We use Llava 1.5 version from [ModelScope](https://modelscope.cn/models/llava-hf/llava-1.5-7b-hf) or download using comand:
```
pip install modelscope
modelscope download --model llava-hf/llava-1.5-7b-hf
```

**The model for SS metric calculation:** Should download the model for SS metric in [yuxi-liu-wired/CSD](https://huggingface.co/yuxi-liu-wired/CSD/tree/main) under [MIT License](https://huggingface.co/datasets/choosealicense/licenses/blob/main/markdown/mit.md).

### 3. Training Execution
The training framework we used from [ms-swift](https://github.com/modelscope/ms-swift) under [the Apache License (Version 2.0)](https://github.com/modelscope/modelscope/blob/master/LICENSE). We further modified this framework to adapt our attack codease. 

We use Slurm training cluster for training our attack model (Part 1 + Part 2). We provide cluster bash scripts:

#### Part 1: Warm-up (Paper §6.1)
```bash
sbatch ./pthieft_v01/attack/script/SFT.sh
```

Note that you should replace the `--model` argument with the local path to the model you downloaded, and explicitly set the `--output` argument to specify where the trained checkpoints will be saved.

#### Part 2: Reinforcement Learning (Paper §6.2)
```bash
sbatch ./pthieft/attack/script/llava_grpo.sh
```
Note that you should replace the `--model` argument with the local path to the model you trained on the SFT, and explicitly set the `--output` argument to specify where the trained checkpoints will be saved.

The command above will get the lora checkpoints, we must merge them first. 
```bash
sbatch ./pthieft_v01/attack/script/merge.sh
```

#### Part 3: Selected Search (Paper §6.3)

First, sample using:
```bash
swift sample \
    --model YOUR_MERGED_CHECKPOINT \
    --sampler_engine pt \
    --num_return_sequences 10 \ # The `B` in the paper
    --dataset ./data/lexica_dataset/test.json
```

Then run:
```bash
python ./pthieft_v01/attack/data/resample.py --score_metric SS --input_path <input>.jsonl --output_path <out>.json
```
`<input>.jsonl` is the output of the last step. 
`<output>.jsonl` is the final attack results. 

### 4. Evaluation

```bash
python ./pthieft/attack/data/eval.py
```
The final result will be saved in `new_evaluation_results.json`
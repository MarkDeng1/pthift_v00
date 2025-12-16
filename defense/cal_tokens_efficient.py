import datasets
import torch
from diffusers import StableDiffusionPipeline
from utils import build_prompt_with_saved_cap, artists
from transformers import CLIPProcessor, CLIPModel
import numpy as np
import json
import os
from tqdm import tqdm
from eval_token import get_freq
from cal_tokens_kernelshap import sample_subsets, marginal_contribution, shap_kernel, LinearRegression
import random


################################################################################
# CSD model for style similarity based contribution (SS_contribution)
################################################################################

import clip
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPProcessor as CSDCLIPProcessor
from huggingface_hub import hf_hub_download


cache_dir_csd = "./.cache"


class CSD_CLIP(nn.Module):
    def __init__(self, name="vit_large"):
        super(CSD_CLIP, self).__init__()
        if name == "vit_large":
            clipmodel, _ = clip.load("ViT-L/14", download_root=cache_dir_csd)
            self.backbone = clipmodel.visual
            self.embedding_dim = 1024
        elif name == "vit_base":
            clipmodel, _ = clip.load("ViT-B/16", download_root=cache_dir_csd)
            self.backbone = clipmodel.visual
            self.embedding_dim = 768
            self.feat_dim = 512
        else:
            raise Exception("This model is not implemented")

        self.last_layer_style = self.backbone.proj.clone()
        self.last_layer_content = self.backbone.proj.clone()
        self.backbone.proj = None

    @property
    def dtype(self):
        return self.backbone.conv1.weight.dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, input_data):
        feature = self.backbone(input_data)
        style_output = feature @ self.last_layer_style
        style_output = F.normalize(style_output, dim=1, p=2)
        content_output = feature @ self.last_layer_content
        content_output = F.normalize(content_output, dim=1, p=2)
        return feature, content_output, style_output


def get_csd_model_and_processor(device=None):
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CSD_CLIP("vit_large")
    # load CSD weights from HuggingFace: tomg-group-umd/CSD-ViT-L
    csd_ckpt = hf_hub_download(
        repo_id="tomg-group-umd/CSD-ViT-L",
        filename="csd_clip_model_pytorch.pt",
        cache_dir=cache_dir_csd,
    )
    state = torch.load(csd_ckpt, map_location=device)
    model.load_state_dict(state, weights_only=True)
    model.eval()
    model = model.to(device)
    processor = CSDCLIPProcessor.from_pretrained(
        "openai/clip-vit-large-patch14",
        cache_dir=cache_dir_csd,
    )
    return model, processor


def SS_contribution(
    pipeline,
    csd_model,
    csd_processor,
    subject,
    modifier10,
    subset,
):
    """
    Style-similarity based contribution using Stable Diffusion + CSD model.

    For a given subset mask, generate two images:
    - one with included modifiers
    - one with excluded modifiers
    Then measure their style difference in CSD feature space.
    """
    included = [a for a, b in zip(modifier10, subset == 0) if b]
    prompt_included = build_prompt_with_saved_cap(subject, included, artists)

    excluded = [a for a, b in zip(modifier10, subset == 1) if b]
    prompt_excluded = build_prompt_with_saved_cap(subject, excluded, artists)

    with torch.no_grad():
        images = pipeline([prompt_included, prompt_excluded]).images
        inputs = csd_processor(images=images, return_tensors="pt")
        inputs = {k: v.to(csd_model.dtype) for k, v in inputs.items()}
        _, _, style_features = csd_model(inputs["pixel_values"].to(csd_model.device))

    # use squared L2 distance between style features as contribution
    contribution = ((style_features[0] - style_features[1]) ** 2).mean().item()
    return contribution


def kernel_shap_ss(pipeline, csd_model, csd_processor, subject, modifier10):
    """
    Kernel SHAP using SS_contribution (CSD style similarity) instead of CLIP.
    """
    M = len(modifier10)
    nsamples = 2 * M
    subsets = sample_subsets(M, nsamples)
    contributions = []
    weights = []

    for subset in subsets:
        contrib = SS_contribution(
            pipeline,
            csd_model,
            csd_processor,
            subject,
            modifier10,
            subset,
        )
        weight = shap_kernel(M, np.sum(subset))
        contributions.append(contrib)
        weights.append(weight)

    contributions = np.array(contributions)
    weights = np.array(weights)
    subsets = np.array(subsets)

    reg = LinearRegression()
    reg.fit(subsets, contributions, sample_weight=weights)
    shap_values = reg.coef_
    return shap_values

def cal_sim(processor, clip_model, modifier, images):
    inputs = processor(text=['a photo of ' + modifier], images=images, return_tensors="pt", padding=True)
    inputs = inputs.to('cuda')
    with torch.no_grad():
        outputs = clip_model(**inputs)

    image_features = outputs.image_embeds
    text_features = outputs.text_embeds
    # image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
    # text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
    # similarity = torch.matmul(image_features, text_features.T)
    # average_similarity = similarity.mean().item()
    # return average_similarity

    return ((image_features - text_features) ** 2).mean().item()

def cal_spearman(orig_dict_list, dist_dict_list):
    
    total, count = 0, 0
    for i in orig_dict_list.keys():
        orig_dict = orig_dict_list[str(i)]
        dist_dict = dist_dict_list[str(i)]
        orig_dict = {key: abs(orig_dict[key]) for key in orig_dict.keys()}
        if len(orig_dict) <= 2:
            continue

        keys = list(orig_dict.keys())
        if 'None' in keys:
            keys.remove('None')
        values1 = torch.tensor([orig_dict[key] for key in keys])
        values2 = torch.tensor([dist_dict[key] for key in keys])
        rank1 = torch.argsort(torch.argsort(values1))
        rank2 = torch.argsort(torch.argsort(values2))
        n = len(rank1)
        diff_squared = (rank1 - rank2).float().pow(2).sum()
        spearman_corr = 1 - (6 * diff_squared) / (n * (n**2 - 1))
        count += 1
        total += spearman_corr.item()
        print(f'{len(orig_dict)} {spearman_corr.item()}')
    total /= count

    return total


def kernel_shap(pipeline, clip_model, processor, subject, modifier10):
    
    M = len(modifier10) 
    nsamples = 2 * M
    # subsets = balanced_sampling(M, nsamples)
    subsets = sample_subsets(M, nsamples)
    shap_values = []
    weights = []
    contributions = []


    for subset in subsets:
        contribution = marginal_contribution(
            pipeline,
            clip_model,
            processor,
            subject,
            modifier10,
            subset
        )
        weight = shap_kernel(M, np.sum(subset))  
        contributions.append(contribution)
        weights.append(weight)
    

    contributions = np.array(contributions)
    weights = np.array(weights)
    subsets = np.array(subsets)


    reg = LinearRegression()
    reg.fit(subsets, contributions, sample_weight=weights)
    shap_values = reg.coef_  
    
    return shap_values

if __name__ == '__main__':
    trainset = datasets.load_dataset('vera365/lexica_dataset', split='train', cache_dir='data/lexica_dataset')
    testset = datasets.load_dataset('vera365/lexica_dataset', split='test', cache_dir='data/lexica_dataset')
    fullset = datasets.concatenate_datasets([trainset, testset])
    pipeline = StableDiffusionPipeline.from_pretrained(
        # "CompVis/stable-diffusion-v1-4",
        "stabilityai/stable-diffusion-2-1-base",
        torch_dtype=torch.float16,
        cache_dir="data/stable-diffusion"
    )
    pipeline.safety_checker = None
    pipeline = pipeline.to('cuda')
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir="data/clip")
    clip_model = clip_model.to('cuda')
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", cache_dir="data/clip")
    save_path = 'output/stats'
    os.makedirs(save_path, exist_ok=True)

    freq_dict = get_freq()
    dict_path = os.path.join(save_path, 'eff_kernelshap_dict.csv')
    if os.path.exists(dict_path):
        with open(dict_path, 'r') as f:
            shap_dict = json.load(f)
    else:
        shap_dict = {k: None for k in freq_dict.keys()}
    for idx, modifier in tqdm(enumerate(freq_dict.keys())):
        if shap_dict[modifier] is not None:
            # print(f"Found {idx}! skip")
            continue
        for sample in fullset:
            subject = sample['subject']
            modifier10 = sample['modifier10']
            if modifier in modifier10:
                if len(modifier10) > 50:
                    modifier10 = [i for i in modifier10 if i != modifier]
                    modifier10 = random.sample(modifier10, 9)
                    modifier10.append(modifier)
                print(f'calculating {modifier}...')
                if ss_contribution:
                    shapley_value = kernel_shap_ss(pipeline, clip_model, processor, subject, modifier10)
                else:
                    shapley_value = kernel_shap(pipeline, clip_model, processor, subject, modifier10)
                for m, v in zip(modifier10, shapley_value):
                    shap_dict[m] = v
                    print(f'{m} {v}')
                break

        with open(dict_path, 'w') as f:
            json.dump(shap_dict, f)

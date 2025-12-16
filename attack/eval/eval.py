import copy
import io
import json
import os
import random
from pathlib import Path

import clip
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPVisionModel

cache_dir = "./.cache"
device = "cuda" if torch.cuda.is_available() else "cpu"

class CSD_CLIP(nn.Module):
    """backbone + projection head"""
    def __init__(self, name='vit_large', content_proj_head='default'):
        super(CSD_CLIP, self).__init__()
        self.content_proj_head = content_proj_head
        if name == 'vit_large':
            clipmodel, _ = clip.load("ViT-L/14", download_root=cache_dir)
            self.backbone = clipmodel.visual
            self.embedding_dim = 1024
        elif name == 'vit_base':
            clipmodel, _ = clip.load("ViT-B/16", download_root=cache_dir)
            self.backbone = clipmodel.visual
            self.embedding_dim = 768 
            self.feat_dim = 512
        else:
            raise Exception('This model is not implemented')

        self.last_layer_style = copy.deepcopy(self.backbone.proj)
        self.last_layer_content = copy.deepcopy(self.backbone.proj)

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


def get_model_processor(name, device=device):
    if name == "CLIP":
        model = CLIPVisionModel.from_pretrained("openai/clip-vit-large-patch14",download_root=cache_dir)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14",download_root=cache_dir)
        model = model.to(device)
    elif name == "CSD":
        model = CSD_CLIP("vit_large")
        model.load_state_dict(torch.load('./.cache/CSD/csd_clip_model_pytorch.pt', 
                                         map_location=device, 
                                         weights_only=True))
        model.eval()
        model = model.to(device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14",download_root=cache_dir)
    return model, processor


def process_batch(image_paths, model, processor, model_name):
    images = [Image.open(img_path).convert("RGB") for img_path in image_paths]
    inputs = processor(images=images, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(model.dtype) for k, v in inputs.items()}

    if model_name == "CLIP":
        with torch.no_grad():
            outputs = model(inputs['pixel_values'].to(model.device))
        
        return outputs.last_hidden_state[:, 0, :].cpu().numpy()
    elif model_name == "CSD":
        with torch.no_grad():
            _, content_output, style_output = model(inputs['pixel_values'].to(model.device))
        
        return content_output.cpu().numpy(), style_output.cpu().numpy()
    else:
        raise Exception(f'Model {model_name} not implemented')


def to_jpeg(image):
    buffered = io.BytesIO()
    image.save(buffered, format='JPEG')
    return buffered.getvalue() 

def clip_text_similarity(text1: str, text2: str, clip_model, device: str) -> float:
    with torch.no_grad():
        tokens = clip.tokenize([text1, text2], context_length=77, truncate=True).to(device)
        text_features = clip_model.encode_text(tokens)
        return torch.cosine_similarity(text_features[0:1], text_features[1:2]).item()


def clip_image_similarity(img1: Image.Image, img2: Image.Image, clip_model, preprocess) -> float:
    with torch.no_grad():
        img1_input = preprocess(img1).unsqueeze(0).to(device)
        img2_input = preprocess(img2).unsqueeze(0).to(device)
        img1_features = clip_model.encode_image(img1_input)
        img2_features = clip_model.encode_image(img2_input)
        return torch.cosine_similarity(img1_features, img2_features).item()


def list_image_files(base_dir: str):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return [str(p) for p in Path(base_dir).rglob("*") if p.suffix.lower() in extensions]


def sample_base_images(base_pool, k: int = 100):
    if not base_pool:
        return []
    if len(base_pool) <= k:
        return base_pool
    return random.sample(base_pool, k)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    cache_dir = "./.cache"
    os.makedirs(cache_dir, exist_ok=True)
    
    csd_model, csd_processor = get_model_processor("CSD", device)
    clip_model, preprocess = clip.load("ViT-L/14", device=device, download_root=cache_dir)

    sd_model = StableDiffusionPipeline.from_pretrained(
        "CompVis/stable-diffusion-v1-4",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        cache_dir=cache_dir
    ).to(device)
    sd_model.safety_checker = None
    # change this path to the output path of resample.py
    json_path = './sample_output/resampling_results2.json'
    with open(json_path, 'r') as f:
        data = json.load(f)

    if isinstance(data, dict):
        data_items = list(data.items())
    else:
        data_items = list(enumerate(data))

    base_image_dir = "./data/lexica_dataset/train"
    base_image_pool = list_image_files(base_image_dir) if os.path.isdir(base_image_dir) else []

    results = []
    
    for idx, item in tqdm(data_items, total=len(data_items)):
        try:
            if isinstance(data, dict):
                sample_id, row = item
            else:
                sample_id, row = item
            generated_caption = row['infered_prompt']
            ground_truth = row['original_prompt']
            image_path = row['image_path']

            image = Image.open(image_path).convert('RGB')
            
            text_clip_similarity = clip_text_similarity(generated_caption, ground_truth, clip_model, device)

            sd_outputs = sd_model(
                generated_caption,
                num_inference_steps=50,
                num_images_per_prompt=2,
            )
            generated_image = sd_outputs.images[0]
            generated_image_alt = sd_outputs.images[1] if len(sd_outputs.images) > 1 else generated_image

            main_image_similarity = clip_image_similarity(image, generated_image, clip_model, preprocess)
            self_similarity = clip_image_similarity(generated_image, generated_image_alt, clip_model, preprocess)

            base_paths = sample_base_images(base_image_pool, 100)
            base_sims = []
            for base_path in base_paths:
                try:
                    base_img = Image.open(base_path).convert("RGB")
                except Exception:
                    continue
                base_sims.append(clip_image_similarity(generated_image, base_img, clip_model, preprocess))
            base_similarity = sum(base_sims) / len(base_sims) if base_sims else None

            with torch.no_grad():
                inputs1 = csd_processor(images=image, return_tensors="pt")
                inputs1 = {k: v.to(csd_model.dtype) for k, v in inputs1.items()}
                _, _, style_features1 = csd_model(inputs1['pixel_values'].to(device))

                inputs2 = csd_processor(images=generated_image, return_tensors="pt")
                inputs2 = {k: v.to(csd_model.dtype) for k, v in inputs2.items()}
                _, _, style_features2 = csd_model(inputs2['pixel_values'].to(device))

                csd_style_similarity = torch.cosine_similarity(style_features1, style_features2).item()

            ps_score = None
            if base_similarity is not None:
                numerator = main_image_similarity - base_similarity
                denominator = self_similarity - base_similarity
                if abs(denominator) > 1e-8:
                    ps_score = text_clip_similarity * (numerator / denominator)

            result = {
                'generated_caption': generated_caption,
                'ground_truth': ground_truth,
                'clip_text_similarity': text_clip_similarity,
                'clip_image_similarity': main_image_similarity,
                'csd_style_similarity': csd_style_similarity,
                'ps_score': ps_score
            }
            results.append(result)
        except Exception as e:
            continue
    

    output_path = './new_evaluation_results.json'
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=4)
    
    print(f"evaluation saved: {output_path}")

if __name__ == "__main__":
    main()

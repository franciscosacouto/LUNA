"""
Occlusion Sensitivity explainability script for MedImageInsights (DaViT backbone).

Reference: Zeiler & Fergus, Visualizing and Understanding Convolutional Networks,
           ECCV 2014. https://arxiv.org/abs/1311.5308

Usage:
    python src/modules/script/explainability/run_occlusion.py \
        --checkpoint checkpoints/fold_00/best_loss_and_adamw-epoch=42-val_loss=0.52.ckpt \
        --image_path /nas-ctm01/datasets/public/medical_datasets/lung_ct_datasets/nlst/preprocessed_data/protocol_5/2d/108766_1.npy \
        --pid 108766 \
        --output_dir results/explainability \
        --patch_size 32 \
        --stride 16
"""

import argparse
import sys
import os
import torch
import numpy as np

project_root = "/nas-ctm01/homes/fmferreira/LUNA"
if project_root not in sys.path:
    sys.path.append(project_root)

from src.modules.architecture.MedImage import MedicalVisionEncoder
from src.modules.architecture.CTClip import ClinicalTextEncoder
from src.modules.architecture.fusion import MultiModalFusionModule
from src.modules.architecture.system import EncoderDecoderSystem
from src.modules.explainability.occlusion import OcclusionSensitivity, visualize_occlusion
from model_setup import get_encoders


def load_image(image_path):
    """Load a 2D CT slice → (1, 3, H, W) float tensor, matching the data loader."""
    if image_path.endswith('.pt'):
        img = torch.load(image_path, map_location='cpu')
    elif image_path.endswith('.npy'):
        img = torch.from_numpy(np.load(image_path).astype(np.float32))
    else:
        raise ValueError(f"Unsupported format: {image_path}. Use .pt or .npy.")

    if img.dim() == 2:                          # (H, W) grayscale
        img = img.unsqueeze(0).repeat(3, 1, 1)  # → (3, H, W)
    elif img.dim() == 3 and img.shape[0] == 1:
        img = img.repeat(3, 1, 1)               # → (3, H, W)
    if img.dim() == 3:
        img = img.unsqueeze(0)                  # → (1, 3, H, W)
    return img.float()


def build_model(checkpoint_path, config, device):
    raw_encoders = get_encoders(config.get('image_encoder'), config.get('text_encoder'), device)

    vision_net = MedicalVisionEncoder(raw_encoders.get('vision'))
    text_net = (ClinicalTextEncoder(raw_encoders.get('language'))
                if raw_encoders.get('language') is not None else None)
    fusion_module = MultiModalFusionModule(vision_net=vision_net, text_net=text_net, config=config)

    fusion_module.eval()
    with torch.no_grad():
        dummy = {'image': torch.zeros(1, 3, 224, 224).to(device)}
        fusion_module.to(device)
        feat_dim = fusion_module(dummy, tokenizer=None).shape[-1]

    out_features = 1 if getattr(config, 'Binary_model', False) else 2
    survival_head = torch.nn.Sequential(
        torch.nn.BatchNorm1d(feat_dim),
        torch.nn.Linear(feat_dim, 128), torch.nn.ReLU(), torch.nn.Dropout(0.5),
        torch.nn.Linear(128, 128),      torch.nn.ReLU(), torch.nn.Dropout(0.5),
        torch.nn.Linear(128, out_features),
    )

    system = EncoderDecoderSystem(
        fusion_module=fusion_module,
        survival_head=survival_head,
        learning_rate=1e-4,
        tokenizer=None,
        config=config,
        fold_id=0,
    )

    ckpt = torch.load(checkpoint_path, map_location=device)
    state_dict = ckpt.get('state_dict', ckpt)
    system.load_state_dict(state_dict, strict=False)
    system.to(device).eval()
    print(f'Checkpoint loaded: {checkpoint_path}')
    return system


def main():
    parser = argparse.ArgumentParser(description='Occlusion Sensitivity for survival model')
    parser.add_argument('--checkpoint',  required=True)
    parser.add_argument('--image_path',  required=True)
    parser.add_argument('--pid',         required=True)
    parser.add_argument('--output_dir',  default='results/explainability')
    parser.add_argument('--patch_size',  type=int, default=32,
                        help='Occlusion patch side length in pixels (default: 32)')
    parser.add_argument('--stride',      type=int, default=16,
                        help='Step between patch centres in pixels (default: 16)')
    parser.add_argument('--config',      default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    if args.config:
        from omegaconf import OmegaConf
        config = OmegaConf.load(args.config)
    else:
        from omegaconf import OmegaConf
        config = OmegaConf.create({
            'image': True, 'text': False, 'tabular': False,
            'Binary_model': False, 'Freeze_weights': True,
            'image_encoder': 'MedImageInsights', 'text_encoder': None,
        })

    model = build_model(args.checkpoint, config, device)

    img_tensor = load_image(args.image_path).to(device)
    print(f'Image shape: {tuple(img_tensor.shape)}')

    _, _, H, W = img_tensor.shape
    n_h = len(range(0, H, args.stride))
    n_w = len(range(0, W, args.stride))
    print(f'Grid: {n_h}×{n_w} = {n_h*n_w} forward passes')

    explainer = OcclusionSensitivity(model, patch_size=args.patch_size, stride=args.stride)
    sensitivity, baseline_prob = explainer.compute(img_tensor)

    visualize_occlusion(
        image_tensor=img_tensor.cpu(),
        sensitivity=sensitivity,
        baseline_prob=baseline_prob,
        pid=args.pid,
        output_dir=args.output_dir,
    )


if __name__ == '__main__':
    main()

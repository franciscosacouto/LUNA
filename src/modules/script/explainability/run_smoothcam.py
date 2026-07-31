"""
smoothgrad explainability script for MedImageInsights (DaViT backbone).

Loads a trained EncoderDecoderSystem checkpoint and generates smoothgrad heatmaps
showing which spatial regions of the CT image drive the Weibull survival prediction.

Usage:
    python run_smoothgrad.py \
        --checkpoint checkpoints/fold_00/best_model-epoch=10-val_loss=0.42.ckpt \
        --image_path /path/to/patient_slice.pt \
        --pid 100913 \
        --output_dir results/explainability \
        --target scale

Image file:
    .pt  — torch.save'd tensor of shape (C, H, W) or (1, C, H, W)
    .npy — numpy array of the same shape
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
from modules.explainability.smoothgrad import DaViTSaliency, visualize_saliency
from model_setup import get_encoders


def load_image(image_path):
    """
    Load a 2D CT slice, matching the data loader's preprocessing:
      .npy (H, W) grayscale → repeat to (3, H, W) → batch → (1, 3, H, W)
    """
    if image_path.endswith('.pt'):
        img = torch.load(image_path, map_location='cpu')
    elif image_path.endswith('.npy'):
        img = torch.from_numpy(np.load(image_path).astype(np.float32))
    else:
        raise ValueError(f"Unsupported format: {image_path}. Use .pt or .npy.")

    if img.dim() == 2:          # (H, W) grayscale — same as data loader
        img = img.unsqueeze(0).repeat(3, 1, 1)  # → (3, H, W)
    elif img.dim() == 3 and img.shape[0] == 1:  # (1, H, W)
        img = img.repeat(3, 1, 1)               # → (3, H, W)
    # (3, H, W) or (C, H, W) → add batch dim
    if img.dim() == 3:
        img = img.unsqueeze(0)                  # → (1, 3, H, W)
    return img.float()


def build_model(checkpoint_path, config, device):
    """Reconstruct and load the trained EncoderDecoderSystem from a Lightning checkpoint."""
    raw_encoders = get_encoders(config.get('image_encoder'), config.get('text_encoder'), device)

    vision_net = MedicalVisionEncoder(raw_encoders.get('vision'))
    text_net = (ClinicalTextEncoder(raw_encoders.get('language'))
                if raw_encoders.get('language') is not None else None)
    fusion_module = MultiModalFusionModule(vision_net=vision_net, text_net=text_net, config=config)

    # Infer combined feature dim dynamically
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
    parser = argparse.ArgumentParser(description='smoothgrad for MedImageInsights survival model')
    parser.add_argument('--checkpoint',  required=True,  help='Path to Lightning .ckpt file')
    parser.add_argument('--image_path',  required=True,  help='Path to 2D CT image (.pt or .npy)')
    parser.add_argument('--pid',         required=True,  help='Patient ID for filename labelling')
    parser.add_argument('--output_dir',  default='results/explainability')
    parser.add_argument('--target',      default='scale', choices=['scale', 'shape'],
                        help="'scale' = log_scale (expected survival time); "
                             "'shape' = log_shape (hazard curve shape)")
    parser.add_argument('--config',      default=None,
                        help='Path to Hydra config YAML (optional)')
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

    explainer = DaViTSaliency(model)
    print(f'Computing saliency map (Weibull {args.target}, SmoothGrad n=20)...')
    saliency = explainer.compute(img_tensor, target=args.target)

    visualize_saliency(
        image_tensor=img_tensor.cpu(),
        saliency_2d=saliency,
        pid=args.pid,
        output_dir=args.output_dir,
    )


if __name__ == '__main__':
    main()

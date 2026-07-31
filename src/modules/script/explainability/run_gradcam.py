"""
Grad-CAM explainability script for MedImageInsights (DaViT backbone).

Reference: Selvaraju et al., Grad-CAM: Visual Explanations from Deep Networks
           via Gradient-based Localization, arXiv:1610.02391, ICCV 2017.

Usage:
    python src/modules/script/explainability/run_gradcam.py \
        --checkpoint checkpoints/fold_00/best_loss_and_adamw-epoch=42-val_loss=0.52.ckpt \
        --image_path /nas-ctm01/datasets/public/medical_datasets/lung_ct_datasets/nlst/preprocessed_data/protocol_5/2d/100913_1.npy \
        --pid 100913 \
        --output_dir results/explainability

    # Change target or stage:
    python ... --target scale --stage 1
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
from src.modules.explainability.gradcam import DaViTGradCAM, visualize_gradcam
from model_setup import get_encoders


def load_image(image_path):
    if image_path.endswith('.pt'):
        img = torch.load(image_path, map_location='cpu')
    elif image_path.endswith('.npy'):
        img = torch.from_numpy(np.load(image_path).astype(np.float32))
    else:
        raise ValueError(f"Unsupported format: {image_path}. Use .pt or .npy.")

    if img.dim() == 2:
        img = img.unsqueeze(0).repeat(3, 1, 1)
    elif img.dim() == 3 and img.shape[0] == 1:
        img = img.repeat(3, 1, 1)
    if img.dim() == 3:
        img = img.unsqueeze(0)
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
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint',  required=True)
    parser.add_argument('--image_path',  required=True)
    parser.add_argument('--pid',         required=True)
    parser.add_argument('--output_dir',  default='results/explainability')
    parser.add_argument('--config',      default=None)
    parser.add_argument('--target',      default='survival_5y',
                        choices=['survival_5y', 'scale', 'shape'],
                        help='Score to differentiate. Default: survival_5y.')
    parser.add_argument('--stage',       default=2, type=int, choices=[0, 1, 2, 3],
                        help='DaViT stage to hook [0-3]. Default: 2 (14×14).')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

    explainer = DaViTGradCAM(model, stage=args.stage)
    print(f'Computing Grad-CAM (stage={args.stage}, target={args.target})...')
    cam_2d, img_np = explainer.compute(img_tensor, target=args.target)

    visualize_gradcam(
        image_tensor=img_tensor.cpu(),
        cam_2d=cam_2d,
        img_np=img_np,
        pid=args.pid,
        output_dir=args.output_dir,
        target=args.target,
        stage=args.stage,
    )


if __name__ == '__main__':
    main()

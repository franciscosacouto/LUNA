"""
DaViT feature map visualization — Figure 5 style from Ding et al. ECCV 2022.

Usage:
    python src/modules/script/explainability/run_davit_featuremaps.py \
        --checkpoint checkpoints/fold_00/best_loss_and_adamw-epoch=42-val_loss=0.52.ckpt \
        --image_path /nas-ctm01/datasets/public/medical_datasets/lung_ct_datasets/nlst/preprocessed_data/protocol_5/2d/ws/218357_0.npy \
        --pid 218357 \
        --output_dir results/explainability \
        --config Configs/config_ws.yaml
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
from src.modules.explainability.davit_featuremaps import DaViTFeatureMaps
from model_setup import get_encoders


def load_image(image_path):
    if image_path.endswith('.pt'):
        img = torch.load(image_path, map_location='cpu')
    elif image_path.endswith('.npy'):
        img = torch.from_numpy(np.load(image_path).astype(np.float32))
    else:
        raise ValueError(f"Unsupported format: {image_path}")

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
    system.load_state_dict(ckpt.get('state_dict', ckpt), strict=False)
    system.to(device).eval()
    print(f'Checkpoint loaded: {checkpoint_path}')
    return system


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--image_path', required=True)
    parser.add_argument('--pid',        required=True)
    parser.add_argument('--output_dir', default='results/explainability')
    parser.add_argument('--config',     default=None)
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

    vis = DaViTFeatureMaps(model)
    vis.visualize(img_tensor, pid=args.pid, output_dir=args.output_dir)


if __name__ == '__main__':
    main()

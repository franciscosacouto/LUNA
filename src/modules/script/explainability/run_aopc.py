"""
AOPC evaluation script — compares all saliency methods on one image.

Computes SmoothGrad, GradCAM, EigenCAM and Occlusion maps, then ranks them
by AOPC (Area Over the Perturbation Curve): how fast does P(death<5y) drop
when pixels are removed in order of their claimed importance?

Usage:
    python src/modules/script/explainability/run_aopc.py \
        --checkpoint checkpoints/fold_00/best_loss_and_adamw-epoch=42-val_loss=0.52.ckpt \
        --image_path /nas-ctm01/datasets/public/medical_datasets/lung_ct_datasets/nlst/preprocessed_data/protocol_5/2d/108766_1.npy \
        --pid 108766 \
        --output_dir results/explainability

    # Faster run (fewer AOPC steps, skip slow methods):
    python ... --steps 25 --skip_occlusion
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
from src.modules.explainability.smoothgrad import DaViTSaliency
from src.modules.explainability.gradcam import DaViTGradCAM
from src.modules.explainability.eigencam import DaViTEigenCAM
from src.modules.explainability.occlusion import OcclusionSensitivity
from src.modules.explainability.aopc import AOPC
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
    parser.add_argument('--checkpoint',    required=True)
    parser.add_argument('--image_path',    required=True)
    parser.add_argument('--pid',           required=True)
    parser.add_argument('--output_dir',    default='results/explainability')
    parser.add_argument('--config',        default=None)
    parser.add_argument('--steps',         default=50, type=int,
                        help='Number of AOPC perturbation steps. Default: 50.')
    parser.add_argument('--max_fraction',  default=0.5, type=float,
                        help='Max fraction of pixels to occlude. Default: 0.5.')
    parser.add_argument('--skip_occlusion', action='store_true',
                        help='Skip OcclusionSensitivity (slowest method).')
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

    saliency_maps = {}

    print('Computing SmoothGrad...')
    sg = DaViTSaliency(model)
    saliency_maps['SmoothGrad'] = sg.compute(img_tensor, target='scale')

    print('Computing GradCAM...')
    gc = DaViTGradCAM(model, stage=2)
    saliency_maps['GradCAM'], _ = gc.compute(img_tensor, target='survival_5y')

    print('Computing EigenCAM...')
    ec = DaViTEigenCAM(model)
    saliency_maps['EigenCAM'], _ = ec.compute(img_tensor)

    if not args.skip_occlusion:
        print('Computing OcclusionSensitivity (slow)...')
        oc = OcclusionSensitivity(model, patch_size=32, stride=16)
        saliency_maps['Occlusion'], baseline_prob = oc.compute(img_tensor)
    else:
        baseline_prob = None

    # Random ordering baseline
    saliency_maps['Random'] = None

    print(f'\nRunning AOPC (steps={args.steps}, max_fraction={args.max_fraction})...')
    evaluator = AOPC(model, steps=args.steps, max_fraction=args.max_fraction)
    results = evaluator.compute(img_tensor, saliency_maps)

    print('\n--- AOPC Results ---')
    for name, r in sorted(results.items(), key=lambda x: x[1]['aopc'], reverse=True):
        print(f'  {name:16s}  AOPC = {r["aopc"]:+.4f}')

    evaluator.plot(results, pid=args.pid, output_dir=args.output_dir,
                   baseline_prob=baseline_prob)


if __name__ == '__main__':
    main()

"""
Generates Captum-based explainability figures (Integrated Gradients +
Occlusion) for a sample of test patients.

Both methods are peer-reviewed, widely cited, and treat the model as a
black-box function — no DaViT-specific layer/stage assumptions, unlike the
custom gradcam.py / davit_featuremaps.py / run_davit_heatmaps.py scripts in
this repo. Suitable for inclusion in a paper as a validated explainability
result.

Usage (submit via sbatch — do NOT run directly on the login node):
    python src/modules/script/explainability/run_captum_explain.py \
        --checkpoint checkpoints/fold_00/best.ckpt \
        --data_root /nas-ctm01/datasets/.../preprocessed_data/protocol_5/2d/ws \
        --csv /path/to/test_split.csv \
        --output_dir results/explainability/captum \
        --config Configs/config_ws.yaml \
        --n_samples 20
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch

project_root = "/nas-ctm01/homes/fmferreira/LUNA"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.modules.architecture.MedImage import MedicalVisionEncoder
from src.modules.architecture.CTClip import ClinicalTextEncoder
from src.modules.architecture.fusion import MultiModalFusionModule
from src.modules.architecture.system import EncoderDecoderSystem
from src.modules.explainability.captum_explain import CaptumExplainer
from model_setup import get_encoders


# ---------------------------------------------------------------------------
# Model (same pattern as run_davit_heatmaps.py)
# ---------------------------------------------------------------------------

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
    print(f'[MODEL] Checkpoint loaded: {checkpoint_path}')
    return system


# ---------------------------------------------------------------------------
# Image loading (same pattern as run_davit_heatmaps.py)
# ---------------------------------------------------------------------------

def load_image(image_path):
    if image_path.endswith('.pt'):
        img = torch.load(image_path, map_location='cpu')
    elif image_path.endswith('.npy'):
        img = torch.from_numpy(np.load(image_path).astype(np.float32))
    else:
        raise ValueError(f'Unsupported format: {image_path}')

    if img.dim() == 2:
        img = img.unsqueeze(0).repeat(3, 1, 1)
    elif img.dim() == 3 and img.shape[0] == 1:
        img = img.repeat(3, 1, 1)
    if img.dim() == 3:
        img = img.unsqueeze(0)
    return img.float()   # (1, 3, H, W)


def find_image_path(data_root, pid):
    matches = glob.glob(os.path.join(data_root, f'{pid}_*.npy'))
    if not matches:
        matches = glob.glob(os.path.join(data_root, f'{pid}.npy'))
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data_root',  required=True)
    parser.add_argument('--csv',        required=True)
    parser.add_argument('--output_dir', default='results/explainability/captum')
    parser.add_argument('--config',     default=None)
    parser.add_argument('--n_samples',  default=20, type=int)
    parser.add_argument('--event_col',  default='true_event')
    parser.add_argument('--time_col',   default='fup_days')
    parser.add_argument('--ig_steps',   default=50, type=int,
                        help='Integrated Gradients interpolation steps (default: 50)')
    parser.add_argument('--occlusion_patch', default=16, type=int)
    parser.add_argument('--occlusion_stride', default=8, type=int)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[DEVICE] {device}')

    from omegaconf import OmegaConf
    config = (OmegaConf.load(args.config) if args.config else OmegaConf.create({
        'image': True, 'text': False, 'tabular': False,
        'Binary_model': False, 'Freeze_weights': True,
        'image_encoder': 'MedImageInsights', 'text_encoder': None,
    }))

    model = build_model(args.checkpoint, config, device)
    explainer = CaptumExplainer(model)

    meta_df = pd.read_csv(args.csv)

    def _collect(df_group, target, label):
        rows = []
        for _, row in df_group.sample(frac=1, random_state=0).iterrows():
            pid = str(int(row['pid']))
            img_path = find_image_path(args.data_root, pid)
            if img_path is None:
                print(f'[SKIP] PID {pid} — no .npy found in {args.data_root}')
                continue
            rows.append((row, img_path))
            if len(rows) >= target:
                break
        if len(rows) < target:
            print(f'[WARN] Only {len(rows)}/{target} {label} samples have images.')
        return rows

    half = args.n_samples // 2
    df_died = meta_df[meta_df[args.event_col] == 1]
    df_censored = meta_df[meta_df[args.event_col] == 0]

    died_rows = _collect(df_died, half, 'death')
    censored_rows = _collect(df_censored, half, 'censored')

    all_rows = [r for pair in zip(died_rows, censored_rows) for r in pair]
    all_rows += died_rows[len(censored_rows):] + censored_rows[len(died_rows):]

    for row, img_path in all_rows:
        pid = str(int(row['pid']))
        event = int(row[args.event_col])
        fup_days = float(row[args.time_col])

        img_tensor = load_image(img_path).to(device)

        prob_death_5y = explainer._forward_survival_prob(img_tensor).item()
        ig_map = explainer.integrated_gradients(img_tensor, n_steps=args.ig_steps)
        occ_map = explainer.occlusion(
            img_tensor, patch_size=args.occlusion_patch, stride=args.occlusion_stride
        )

        explainer.visualize(
            img_tensor, ig_map, occ_map, pid=pid,
            output_dir=args.output_dir,
            event=event, fup_days=fup_days, prob_death_5y=prob_death_5y,
        )

    n_death = sum(1 for r, _ in all_rows if int(r[args.event_col]) == 1)
    n_censored = sum(1 for r, _ in all_rows if int(r[args.event_col]) == 0)
    print(f'\n[DONE] {len(all_rows)} figures saved -> {args.output_dir}  '
          f'(death={n_death}, censored={n_censored})')


if __name__ == '__main__':
    main()

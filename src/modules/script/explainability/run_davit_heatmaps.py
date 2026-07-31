"""
DaViT activation heatmaps — adapted from TinyViT-SAM multi-stage visualization.

Each DaViT stage's token activations are summarised as abs-mean across channels,
reshaped to the stage grid, and upsampled to the input resolution. No gradients
are computed — this is a pure forward-pass activation map.

Layout per sample (2 rows × 4 cols):
    Row 0: [Input CT] [Combined overlay] [Combined heatmap] [Survival info]
    Row 1: [Stage 1 56×56] [Stage 2 28×28] [Stage 3 14×14] [Stage 4 7×7]

Usage (submit via sbatch — do NOT run directly on the login node):
    python src/modules/script/explainability/run_davit_heatmaps.py \
        --checkpoint checkpoints/fold_00/best.ckpt \
        --data_root /nas-ctm01/datasets/.../preprocessed_data/protocol_5/2d/ws \
        --csv /path/to/test_split.csv \
        --output_dir results/explainability/heatmaps \
        --config Configs/config_ws.yaml \
        --n_samples 20
"""

import argparse
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

project_root = "/nas-ctm01/homes/fmferreira/LUNA"
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.modules.architecture.MedImage import MedicalVisionEncoder
from src.modules.architecture.CTClip import ClinicalTextEncoder
from src.modules.architecture.fusion import MultiModalFusionModule
from src.modules.architecture.system import EncoderDecoderSystem
from model_setup import get_encoders


# ---------------------------------------------------------------------------
# Stage labels (matches DaViT's 4-stage token grid)
# ---------------------------------------------------------------------------
_STAGE_LABELS = [
    'Stage 1\n(56×56)',
    'Stage 2\n(28×28)',
    'Stage 3\n(14×14)',
    'Stage 4\n(7×7)',
]


# ---------------------------------------------------------------------------
# Model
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
# Image loading (same pattern as run_gradcam.py)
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
    """
    Globs for {pid}_*.npy under data_root.
    Returns the first match, or None if not found.
    """
    matches = glob.glob(os.path.join(data_root, f'{pid}_*.npy'))
    if not matches:
        matches = glob.glob(os.path.join(data_root, f'{pid}.npy'))
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# Feature extraction — forward hooks on all 4 DaViT stages
# ---------------------------------------------------------------------------

def extract_stage_activations(system_model, image_tensor):
    """
    Registers forward hooks on all 4 DaViT stage blocks, runs a single
    no-gradient forward pass, and returns per-stage token data.

    Returns:
        store: dict  stage_idx → {'tokens': (N, C) CPU tensor, 'size': (H_tok, W_tok)}
        log_params: (1, 2) tensor — Weibull log_scale / log_shape
    """
    davit = system_model.fusion_module.vision_net.vision_encoder
    store = {}

    hooks = []
    for i in range(4):
        def make_hook(idx):
            def fwd(m, inp, out):
                # out[0]: (B, N, C)   out[1]: (H_tok, W_tok)
                store[idx] = {
                    'tokens': out[0].squeeze(0).detach().cpu(),  # (N, C)
                    'size':   out[1],
                }
            return fwd
        hooks.append(davit.blocks[i].register_forward_hook(make_hook(i)))

    try:
        with torch.no_grad():
            # Full system forward — hooks fire as the image passes through DaViT
            log_params = system_model({'image': image_tensor})
    finally:
        for h in hooks:
            h.remove()

    return store, log_params


# ---------------------------------------------------------------------------
# Token → heatmap
# ---------------------------------------------------------------------------

def tokens_to_heatmap(tokens, spatial_size, H, W):
    """
    Collapses (N, C) token tensor to a (H, W) spatial heatmap.

    Equivalent to TinyViT's feat.abs().mean(dim=1) but for the token layout:
        abs().mean(dim=-1)  →  (N,)  →  reshape (H_tok, W_tok)  →  upsample (H, W)
    """
    H_tok, W_tok = spatial_size
    heat = tokens.abs().mean(dim=-1)                                    # (N,)
    heat_2d = heat.reshape(H_tok, W_tok).numpy()                        # (H_tok, W_tok)
    heat_t = torch.tensor(heat_2d).unsqueeze(0).unsqueeze(0).float()   # (1, 1, H_tok, W_tok)
    heat_up = F.interpolate(heat_t, size=(H, W), mode='bilinear', align_corners=False)
    return heat_up[0, 0].numpy()                                        # (H, W)


def normalize_scoremap(m):
    if m.min() == m.max():
        return np.zeros_like(m)
    return (m - m.min()) / (m.max() - m.min())


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def generate_heatmaps(system_model, image_tensor, pid, event, fup_days,
                      save_dir, sample_idx=0):
    """
    Produce a 2-row × 4-col figure and save it.

    Args:
        system_model:  EncoderDecoderSystem in eval mode.
        image_tensor:  FloatTensor (1, 3, H, W).
        pid:           patient ID (str or int).
        event:         int — 1 = death, 0 = censored.
        fup_days:      float — follow-up time in days (raw, not normalised).
        save_dir:      output directory.
        sample_idx:    index used in filename.
    """
    os.makedirs(save_dir, exist_ok=True)
    device = next(system_model.parameters()).device
    img = image_tensor.float().to(device)

    store, log_params = extract_stage_activations(system_model, img)

    # Survival probability at 5 years from Weibull params
    t5y = torch.tensor(1825.0 / 2786.0, device=log_params.device)
    surv = torch.exp(-torch.pow(t5y / torch.exp(log_params[0, 0]),
                                torch.exp(log_params[0, 1])))
    prob_death_5y = (1.0 - surv).item()

    _, _, H, W = image_tensor.shape

    heatmaps_up = [
        tokens_to_heatmap(store[i]['tokens'], store[i]['size'], H, W)
        for i in range(4)
    ]
    # Use channel 0 as greyscale display (DaViT input is 3-channel repeat of CT slice)
    img_np = normalize_scoremap(image_tensor[0, 0].cpu().numpy())

    # -----------------------------------------------------------------------
    # Figure layout — Input CT + Stage 4 (7×7)
    # -----------------------------------------------------------------------
    event_str  = 'Death' if int(event) == 1 else 'Censored'
    stage4_map = heatmaps_up[3]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].imshow(img_np, cmap='gray')
    axes[0].set_title('Input CT', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(img_np, cmap='gray')
    axes[1].imshow(normalize_scoremap(stage4_map), cmap='jet', alpha=0.55, vmin=0, vmax=1)
    axes[1].set_title('Stage 4 (7×7)', fontsize=12)
    axes[1].axis('off')
    sm = plt.cm.ScalarMappable(cmap='jet', norm=plt.Normalize(vmin=stage4_map.min(), vmax=stage4_map.max()))
    sm.set_array([])
    plt.colorbar(sm, ax=axes[1], fraction=0.046, pad=0.04, label='Activation Intensity')

    fig.suptitle(
        f'PID {pid}  |  {event_str}  |  FU: {int(fup_days)}d  |  P(death<5y): {prob_death_5y:.3f}',
        fontsize=13, fontweight='bold',
    )

    plt.tight_layout()

    out_path = os.path.join(save_dir, f'heatmap_{sample_idx:03d}_pid{pid}.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='w')
    plt.close(fig)
    print(f'[SAVED] {out_path}')
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True,
                        help='Path to Lightning .ckpt file')
    parser.add_argument('--data_root',  required=True,
                        help='Directory containing {pid}_*.npy image files')
    parser.add_argument('--csv',        required=True,
                        help='CSV with columns: pid, event, fup_days (or similar)')
    parser.add_argument('--output_dir', default='results/explainability/heatmaps')
    parser.add_argument('--config',     default=None,
                        help='OmegaConf YAML config (e.g. Configs/config_ws.yaml)')
    parser.add_argument('--n_samples',  default=20, type=int,
                        help='Number of samples to visualise (default: 20)')
    parser.add_argument('--event_col',  default='true_event',
                        help='CSV column name for the event indicator (default: true_event)')
    parser.add_argument('--time_col',   default='fup_days',
                        help='CSV column name for follow-up days — raw days, not normalised (default: fup_days)')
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

    meta_df = pd.read_csv(args.csv)
    def _collect(df_group, target, label):
        rows = []
        for _, row in df_group.sample(frac=1, random_state=0).iterrows():
            pid      = str(int(row['pid']))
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
    df_died     = meta_df[meta_df[args.event_col] == 1]
    df_censored = meta_df[meta_df[args.event_col] == 0]

    died_rows     = _collect(df_died,     half, 'death')
    censored_rows = _collect(df_censored, half, 'censored')

    # Interleave so death/censored alternate in the output files
    all_rows = [r for pair in zip(died_rows, censored_rows) for r in pair]
    # Append any remainder if groups were unequal
    all_rows += died_rows[len(censored_rows):] + censored_rows[len(died_rows):]

    for sample_idx, (row, img_path) in enumerate(all_rows):
        pid      = str(int(row['pid']))
        event    = int(row[args.event_col])
        fup_days = float(row[args.time_col])

        img_tensor = load_image(img_path).to(device)
        generate_heatmaps(
            system_model=model,
            image_tensor=img_tensor,
            pid=pid,
            event=event,
            fup_days=fup_days,
            save_dir=args.output_dir,
            sample_idx=sample_idx,
        )

    n_death    = sum(1 for r, _ in all_rows if int(r[args.event_col]) == 1)
    n_censored = sum(1 for r, _ in all_rows if int(r[args.event_col]) == 0)
    print(f'\n[DONE] {len(all_rows)} heatmaps saved → {args.output_dir}  '
          f'(death={n_death}, censored={n_censored})')


if __name__ == '__main__':
    main()

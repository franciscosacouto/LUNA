"""
DaViT Feature Map Visualization — adapted from Figure 5 of:

    Ding et al. (2022). DaViT: Dual Attention Vision Transformers.
    ECCV 2022. https://arxiv.org/abs/2204.03645

The paper visualizes a randomly chosen feature channel at each of the four
DaViT stages to show progressive spatial focus: stage 1 captures fine-grained
local texture, stage 4 captures high-level global semantics.

Adaptation for survival analysis:
    Instead of picking a random channel, we select the channel at each stage
    whose activation pattern is most correlated with the survival prediction
    gradient. This keeps the visualisation grounded in the task while following
    the exact same display style as the paper.

This produces a single figure with one row:
    [Original CT] [Stage 1: 56×56] [Stage 2: 28×28] [Stage 3: 14×14] [Stage 4: 7×7]

Usage:
    vis = DaViTFeatureMaps(system_model)
    vis.visualize(image_tensor, pid='218357', output_dir='results/explainability')
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import zoom


class DaViTFeatureMaps:
    """
    Visualises one feature channel per DaViT stage, selected by gradient
    alignment with the 5-year survival score (task-relevant channel selection).
    """

    STAGE_LABELS = ['Stage 1\n(56×56)', 'Stage 2\n(28×28)',
                    'Stage 3\n(14×14)', 'Stage 4\n(7×7)']

    def __init__(self, system_model):
        self.model = system_model
        self._davit = system_model.fusion_module.vision_net.vision_encoder

    def _collect_stage_data(self, img, device):
        """Forward + backward pass capturing activations and gradients at all 4 stages."""
        store = {}

        hooks = []
        for i in range(4):
            def make_hooks(stage_idx):
                def fwd(m, inp, out):
                    store[stage_idx] = {'act': out[0], 'size': out[1]}
                def bwd(m, gi, go):
                    store[stage_idx]['grad'] = go[0].detach()
                h1 = self._davit.blocks[stage_idx].register_forward_hook(fwd)
                h2 = self._davit.blocks[stage_idx].register_full_backward_hook(bwd)
                return h1, h2
            h1, h2 = make_hooks(i)
            hooks += [h1, h2]

        t5y = torch.tensor(1825.0 / 2786.0, device=device)
        try:
            with torch.enable_grad():
                log_params = self.model({'image': img})
                log_scale, log_shape = log_params[0, 0], log_params[0, 1]
                surv = torch.exp(
                    -torch.pow(t5y / torch.exp(log_scale), torch.exp(log_shape))
                )
                (1.0 - surv).backward()
        finally:
            for h in hooks:
                h.remove()

        return store

    @staticmethod
    def _best_channel(act, grad):
        """
        Select the channel most aligned with the survival gradient.

        For each channel c, score = mean over spatial positions of |grad[n,c]| * |act[n,c]|.
        This gives the channel whose activations are both strong and gradient-weighted.
        """
        # act, grad: (N, C)
        scores = (grad.abs() * act.abs()).mean(dim=0)   # (C,)
        return scores.argmax().item()

    @staticmethod
    def _tokens_to_map(tokens, spatial_size, channel_idx, target_H, target_W):
        """
        Reshape (N, C) tokens → (H, W) feature map for one channel, then upsample.
        Follows the same rearrange used in DaViT's ConvEmbed forward.
        """
        H, W = spatial_size
        feat = tokens[:, channel_idx].reshape(H, W).cpu().numpy()   # (H_stage, W_stage)

        # Upsample to original image resolution
        scale_h = target_H / H
        scale_w = target_W / W
        feat = zoom(feat, (scale_h, scale_w), order=1)

        # Normalise to [0, 1]  — same as paper (no explicit normalisation stated,
        # but feature maps need to be in display range)
        feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
        return feat

    def visualize(self, image_tensor, pid, output_dir, alpha=0.6):
        """
        Produce the DaViT Figure-5-style multi-stage feature map plot.

        Args:
            image_tensor: FloatTensor (1, C, H, W).
            pid:          Patient ID string.
            output_dir:   Directory to save the PNG.
            alpha:        Overlay opacity for the feature map heatmap.

        Returns:
            Path to the saved PNG.
        """
        assert image_tensor.shape[0] == 1

        self.model.eval()
        device = next(self.model.parameters()).device
        img = image_tensor.float().to(device)

        store = self._collect_stage_data(img, device)

        _, _, H, W = image_tensor.shape
        display = img.squeeze(0)[0].detach().cpu().numpy()
        display = (display - display.min()) / (display.max() - display.min() + 1e-8)

        n_stages = 4
        fig, axes = plt.subplots(1, n_stages + 1, figsize=(4 * (n_stages + 1), 4))

        # Panel 0: original CT
        axes[0].imshow(display, cmap='gray')
        axes[0].set_title('Input CT', fontsize=11)
        axes[0].axis('off')

        # Panels 1-4: one task-relevant channel per stage
        for i in range(n_stages):
            tokens = store[i]['act'].detach().squeeze(0)   # (N, C)
            grads  = store[i].get('grad', torch.zeros_like(tokens)).squeeze(0)
            spatial_size = store[i]['size']

            ch = self._best_channel(tokens, grads)
            feat_map = self._tokens_to_map(tokens, spatial_size, ch, H, W)

            axes[i + 1].imshow(display, cmap='gray')
            axes[i + 1].imshow(feat_map, cmap='jet', alpha=alpha, vmin=0, vmax=1)
            axes[i + 1].set_title(
                f'{self.STAGE_LABELS[i]}\nch {ch}', fontsize=10
            )
            axes[i + 1].axis('off')

        fig.suptitle(
            f'DaViT Feature Maps (task-relevant channel per stage, Ding et al. ECCV 2022) — PID {pid}',
            fontsize=12
        )
        plt.tight_layout()

        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f'davit_featuremaps_pid_{pid}.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'[SAVED] {out_path}')
        return out_path

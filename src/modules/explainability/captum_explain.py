"""
Validated explainability methods for the survival model, using Captum
(Kokhlikyan et al., 2020 — https://arxiv.org/abs/2009.07896), Meta AI's
peer-reviewed PyTorch interpretability library.

Two independent, well-established methods are used so that agreement between
them is itself evidence of faithfulness — neither shares the other's
assumptions or failure modes:

1. Integrated Gradients (Sundararajan et al., 2017, ICML)
   Axiomatically satisfies Sensitivity + Implementation Invariance — the
   strongest theoretical guarantee among gradient-based attribution methods.
   Operates directly on input pixels via the full forward function, so it
   makes no architecture-specific assumptions. This matters for DaViT
   specifically: its channel-group attention mixes information globally
   across spatial tokens, which weakens Grad-CAM's core assumption that
   feature-map position corresponds to input position. IG sidesteps this
   entirely by never relying on an intermediate layer's spatial layout.

2. Occlusion (Zeiler & Fergus, 2014)
   Perturbation-based, fully model-agnostic — makes NO differentiability or
   gradient assumptions at all. Directly measures: does removing this region
   change the prediction? Provides an independent corroborating signal with a
   completely different failure mode than any gradient-based method.

Both treat the model as a black-box function (image -> P(death < 5y)), so
neither requires picking a layer/stage by intuition the way the custom
gradcam.py / davit_featuremaps.py scripts in this repo do.

Usage:
    explainer = CaptumExplainer(system_model)
    ig_map  = explainer.integrated_gradients(image_tensor)
    occ_map = explainer.occlusion(image_tensor)
    explainer.visualize(image_tensor, ig_map, occ_map, pid='201275',
                        output_dir='results/explainability/captum')
"""

import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from captum.attr import IntegratedGradients, Occlusion


class CaptumExplainer:
    """
    Wraps the survival model's forward pass as a scalar function of the input
    image (P(death < 5y)) and applies Captum's validated attribution methods.
    """

    def __init__(self, system_model):
        self.model = system_model
        self.model.eval()
        self.device = next(system_model.parameters()).device

    def _forward_survival_prob(self, image):
        """P(death < 5y) per sample, shape (B, 1) — the function being attributed."""
        log_params = self.model({'image': image})
        log_scale, log_shape = log_params[:, 0], log_params[:, 1]
        t5y = torch.tensor(1825.0 / 2786.0, device=image.device)
        surv = torch.exp(-torch.pow(t5y / torch.exp(log_scale), torch.exp(log_shape)))
        return (1.0 - surv).unsqueeze(-1)

    def integrated_gradients(self, image_tensor, n_steps=50, baseline=None):
        """
        Sundararajan et al. (2017). baseline defaults to an all-zero image,
        representing "absence of signal" — standard choice for CT/medical
        imaging where zero corresponds to air/no tissue.
        """
        image_tensor = image_tensor.to(self.device)
        if baseline is None:
            baseline = torch.zeros_like(image_tensor)

        ig = IntegratedGradients(self._forward_survival_prob)
        attr = ig.attribute(image_tensor, baselines=baseline, n_steps=n_steps, target=0)
        attr_map = attr.squeeze(0).mean(dim=0).detach().cpu().numpy()
        return self._normalize(attr_map)

    def occlusion(self, image_tensor, patch_size=16, stride=8):
        """
        Zeiler & Fergus (2014)-style sliding-window occlusion. No gradient or
        differentiability assumptions — independent sanity check against IG.
        """
        image_tensor = image_tensor.to(self.device)
        occ = Occlusion(self._forward_survival_prob)
        attr = occ.attribute(
            image_tensor,
            strides=(image_tensor.shape[1], stride, stride),
            sliding_window_shapes=(image_tensor.shape[1], patch_size, patch_size),
            target=0,
        )
        attr_map = attr.squeeze(0).mean(dim=0).detach().cpu().numpy()
        return self._normalize(attr_map)

    @staticmethod
    def _normalize(m):
        m = np.maximum(m, 0)  # keep only risk-increasing evidence (same convention as Grad-CAM's ReLU)
        if m.max() == m.min():
            return np.zeros_like(m)
        return (m - m.min()) / (m.max() - m.min())

    def visualize(self, image_tensor, ig_map, occ_map, pid, output_dir,
                 event=None, fup_days=None, prob_death_5y=None, alpha=0.55):
        os.makedirs(output_dir, exist_ok=True)
        img_np = image_tensor[0, 0].detach().cpu().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(img_np, cmap='gray')
        axes[0].set_title('Input CT', fontsize=12)
        axes[0].axis('off')

        axes[1].imshow(img_np, cmap='gray')
        axes[1].imshow(ig_map, cmap='jet', alpha=alpha, vmin=0, vmax=1)
        axes[1].set_title('Integrated Gradients\n(Sundararajan et al. 2017)', fontsize=11)
        axes[1].axis('off')

        axes[2].imshow(img_np, cmap='gray')
        axes[2].imshow(occ_map, cmap='jet', alpha=alpha, vmin=0, vmax=1)
        axes[2].set_title('Occlusion\n(Zeiler & Fergus 2014)', fontsize=11)
        axes[2].axis('off')

        title = f'PID {pid}'
        if event is not None:
            title += f'  |  {"Death" if int(event) == 1 else "Censored"}'
        if fup_days is not None:
            title += f'  |  FU: {int(fup_days)}d'
        if prob_death_5y is not None:
            title += f'  |  P(death<5y): {prob_death_5y:.3f}'
        fig.suptitle(title, fontsize=13, fontweight='bold')

        plt.tight_layout()
        out_path = os.path.join(output_dir, f'captum_explain_pid_{pid}.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='w')
        plt.close(fig)
        print(f'[SAVED] {out_path}')
        return out_path

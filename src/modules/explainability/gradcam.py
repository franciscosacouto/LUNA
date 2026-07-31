"""
Grad-CAM for MedImageInsights' DaViT backbone.

References:
    Selvaraju, R. R., et al. (2017).
    Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
    arXiv:1610.02391  |  ICCV 2017

Why standard GradCAM on the last layer fails for DaViT:
    DaViT ends with global average pooling over all spatial tokens, which
    distributes gradients uniformly across positions — every token receives
    the same spatial gradient, so the CAM is flat.

Fix — hook an intermediate stage before pooling:
    DaViT's blocks[stage] outputs token tensors (B, N, C) BEFORE pooling.
    At this point spatial gradients still vary, so ∂score/∂A_{n,c} differs
    between tokens. GradCAM's channel-wise GAP of these gradients produces
    meaningful per-channel importance weights that yield a sharp CAM.

    Default target: blocks[2] (Stage 2, 14×14 = 196 tokens, 1024 channels).
    Semantically rich enough that only task-relevant channels fire strongly,
    keeping the weighted sum focused. Shallower stages (0–1) activate too
    broadly (edge/texture features) and produce flat, uninformative CAMs.

GradCAM formula (adapted for token format):
    alpha_c   = (1/N) Σ_n  ∂score/∂A_{n,c}      # channel importance
    cam(n)    = ReLU( Σ_c  alpha_c · A_{n,c} )   # weighted activation
    cam(H, W) = reshape + upsample to input size

Usage:
    explainer = DaViTGradCAM(system_model)
    cam, img_np = explainer.compute(image_tensor, target='survival_5y')
    visualize_gradcam(image_tensor, cam, img_np, pid='100913', output_dir='results/explainability')
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import zoom, gaussian_filter


class DaViTGradCAM:
    """
    Grad-CAM for DaViT-based MedImageInsights survival model.

    Hooks into an intermediate DaViT stage block to capture token activations
    and their gradients, then computes the standard Grad-CAM weighted sum.

    Supported targets:
        'survival_5y'  — P(death before 5 years); combines both Weibull params.
        'scale'        — Weibull log_scale (param 0).
        'shape'        — Weibull log_shape (param 1).
    """

    # Map stage index → expected token grid side (DaViT standard config)
    _STAGE_TOKENS = {0: 56, 1: 28, 2: 14, 3: 7}

    def __init__(self, system_model, stage: int = 2):
        """
        Args:
            system_model: EncoderDecoderSystem — trained Lightning module.
            stage:        DaViT stage index [0-3] to hook. Default 2 (14×14).
        """
        assert stage in self._STAGE_TOKENS, f"stage must be 0-3, got {stage}"
        self.model = system_model
        self.stage = stage
        self._davit = system_model.fusion_module.vision_net.vision_encoder
        self._activations = None
        self._gradients = None
        self._spatial_size = None

    def _register_hooks(self):
        def fwd(module, inp, out):
            self._activations = out[0]      # (B, N, C) — kept on graph for backward
            self._spatial_size = out[1]     # (H_tok, W_tok)
            # Tensor-level gradient hook — fires reliably during backward.
            # requires_grad is True here because checkpointing is disabled and
            # the input image is made to require grad before the forward pass.
            self._activations.register_hook(
                lambda g: setattr(self, '_gradients', g.detach())
            )

        h1 = self._davit.blocks[self.stage].register_forward_hook(fwd)
        return (h1,)

    def compute(self, image_tensor, target: str = 'survival_5y'):
        """
        Compute Grad-CAM spatial heatmap.

        Args:
            image_tensor: FloatTensor (1, C, H, W).
            target:       'survival_5y' | 'scale' | 'shape'.

        Returns:
            cam_2d:  np.ndarray (H, W) in [0, 1].
            img_np:  np.ndarray (H, W, C) normalised image for visualisation.
        """
        assert image_tensor.shape[0] == 1, "Run one image at a time."

        self.model.eval()
        device = next(self.model.parameters()).device

        # requires_grad on the input ensures every downstream tensor is in the
        # computation graph even though the encoder weights are frozen.
        img = image_tensor.float().to(device).requires_grad_(True)

        # gradient_checkpointing reruns the forward pass during backward, which
        # overwrites hook-captured activations and breaks tensor grad hooks.
        # Disable it for this single forward/backward pass only.
        was_checkpointing = getattr(self._davit, 'enable_checkpoint', False)
        self._davit.enable_checkpoint = False

        (h1,) = self._register_hooks()
        try:
            with torch.enable_grad():
                log_params = self.model({'image': img})   # (1, 2)
                score = self._target_score(log_params, target, device)
                score.backward()
        finally:
            h1.remove()
            self._davit.enable_checkpoint = was_checkpointing

        tokens = self._activations.detach()   # (1, N, C)
        grads  = self._gradients              # (1, N, C)
        H_tok, W_tok = self._spatial_size

        # Channel importance: global average pooling of gradients over N tokens
        alpha = grads.mean(dim=1).squeeze(0)   # (C,)

        # Grad-CAM: weighted sum of activations, then ReLU
        cam_flat = (tokens.squeeze(0) * alpha.unsqueeze(0)).sum(dim=1)  # (N,)
        cam_flat = torch.relu(cam_flat).detach().cpu().numpy()
        cam = cam_flat.reshape(H_tok, W_tok)

        # Upsample to original image resolution using bicubic (order=3) to
        # avoid the blocky seams that bilinear leaves at low token resolutions.
        _, _, H, W = image_tensor.shape
        cam = zoom(cam, (H / H_tok, W / W_tok), order=3)
        cam = np.maximum(cam, 0)   # bicubic can introduce small negatives

        # Light Gaussian blur smooths residual grid seams after upsampling.
        # sigma is proportional to the zoom factor so it scales with stage choice.
        smooth_sigma = max(2, (H / H_tok) * 0.5)
        cam = gaussian_filter(cam, sigma=smooth_sigma)

        img_np = img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

        # Suppress background (air) regions
        body_mask = (img_np[:, :, 0] > 0.05).astype(np.float32)
        body_mask = gaussian_filter(body_mask, sigma=6)
        cam = cam * body_mask

        # Normalise to [0, 1]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, img_np

    @staticmethod
    def _target_score(log_params, target, device):
        log_scale, log_shape = log_params[0, 0], log_params[0, 1]
        if target == 'survival_5y':
            t5y = torch.tensor(1825.0 / 2786.0, device=device)
            surv = torch.exp(-torch.pow(t5y / torch.exp(log_scale), torch.exp(log_shape)))
            return 1.0 - surv
        if target == 'scale':
            return log_scale
        if target == 'shape':
            return log_shape
        raise ValueError(f"Unknown target '{target}'. Use 'survival_5y', 'scale', or 'shape'.")


def visualize_gradcam(image_tensor, cam_2d, img_np, pid, output_dir,
                      target='survival_5y', stage=2, alpha=0.55):
    """
    Save a 3-panel figure: original | overlay | standalone heatmap.

    Args:
        image_tensor: FloatTensor (1, C, H, W).
        cam_2d:       np.ndarray (H, W) from DaViTGradCAM.compute().
        img_np:       np.ndarray (H, W, C) normalised image.
        pid:          Patient ID string.
        output_dir:   Directory to save images.
        target:       Target name for figure title.
        stage:        DaViT stage used, for title label.
        alpha:        Overlay opacity.
    """
    os.makedirs(output_dir, exist_ok=True)

    grid = DaViTGradCAM._STAGE_TOKENS[stage]
    display = img_np[:, :, 0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(display, cmap='gray')
    axes[0].set_title('Input image', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(display, cmap='gray')
    axes[1].imshow(cam_2d, cmap='jet', alpha=alpha, vmin=0, vmax=1)
    axes[1].set_title('Grad-CAM overlay', fontsize=12)
    axes[1].axis('off')

    im = axes[2].imshow(cam_2d, cmap='jet', vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title('Grad-CAM', fontsize=12)
    axes[2].axis('off')

    fig.suptitle(
        f'Grad-CAM (DaViT stage {stage}, {grid}×{grid}) — target: {target} — PID {pid}',
        fontsize=14
    )
    plt.tight_layout()

    out_path = os.path.join(output_dir, f'gradcam_stage{stage}_{target}_pid_{pid}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[SAVED] {out_path}')
    return out_path

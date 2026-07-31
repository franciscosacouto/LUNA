"""
Gradient-weighted EigenCAM for MedImageInsights (DaViT backbone).

References:
    Muhammad, M. B., & Yeasin, M. (2020).
    Eigen-CAM: Class Activation Map using Principal Components.
    arXiv:2008.00299  |  IJCNN 2020

    Selvaraju, R. R., et al. (2017).
    Grad-CAM: Visual Explanations from Deep Networks.
    arXiv:1610.02391  |  ICCV 2017

Why standard EigenCAM fails for survival models on CT:
    Plain EigenCAM finds the first PCA direction of the feature map — the
    dominant mode of VISUAL variation. For CT, this is always the air/tissue
    boundary (body edge), regardless of the model's prediction. It is
    completely task-agnostic.

The fix — gradient-weighted EigenCAM:
    The global average pooling makes spatial gradients uniform, but
    CHANNEL-WISE gradients vary: ∂score/∂channel_c differs per channel.
    By weighting each feature channel by |∂score/∂channel_c| before SVD,
    PCA operates in the task-relevant feature subspace — channels that drive
    survival prediction are amplified, irrelevant channels are suppressed.
    The first principal component of this weighted map is both spatially
    discriminative (PCA) and task-aware (gradient weighting).

Usage:
    explainer = DaViTEigenCAM(system_model)
    cam, img_np = explainer.compute(image_tensor)
    visualize_eigencam(image_tensor, cam, img_np, pid='100913', output_dir='results/explainability')
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import zoom


class DaViTEigenCAM:
    """
    Gradient-weighted EigenCAM for DaViT-based MedImageInsights survival model.

    Stage 2 (14×14 = 196 tokens, 1024 channels) is used as the target layer.
    It has the highest singular ratio (23.68) and spatial std (0.34) across
    all four DaViT stages, making its PCA decomposition most spatially meaningful.

    Channel weights are the per-channel gradient of P(death < 5y) w.r.t. the
    stage-2 token activations, averaged over all 196 spatial positions.
    """

    def __init__(self, system_model):
        """
        Args:
            system_model: EncoderDecoderSystem — trained Lightning module.
        """
        self.model = system_model
        self._davit = system_model.fusion_module.vision_net.vision_encoder
        self._activations = None
        self._gradients = None
        self._spatial_size = None

    def _register_hooks(self):
        def fwd(module, inp, out):
            # Keep on graph for backward — do not detach here
            self._activations = out[0]       # (B, N, C)
            self._spatial_size = out[1]      # (H_tok, W_tok)

        def bwd(module, grad_in, grad_out):
            self._gradients = grad_out[0].detach()   # (B, N, C)

        h1 = self._davit.blocks[2].register_forward_hook(fwd)
        h2 = self._davit.blocks[2].register_full_backward_hook(bwd)
        return h1, h2

    def compute(self, image_tensor):
        """
        Compute gradient-weighted EigenCAM spatial heatmap.

        Args:
            image_tensor: FloatTensor (1, C, H, W).

        Returns:
            cam_2d:  np.ndarray (H, W) in [0, 1].
            img_np:  np.ndarray (H, W, C) normalised image for visualisation.
        """
        assert image_tensor.shape[0] == 1, "Run one image at a time."

        self.model.eval()
        device = next(self.model.parameters()).device
        img = image_tensor.float().to(device)
        t5y = torch.tensor(1825.0 / 2786.0, device=device)

        h1, h2 = self._register_hooks()
        try:
            with torch.enable_grad():
                log_params = self.model({'image': img})   # (1, 2)

                # Target: P(death before 5y) — combines both Weibull parameters
                # by their contribution to the actual clinical outcome
                log_scale, log_shape = log_params[0, 0], log_params[0, 1]
                surv = torch.exp(
                    -torch.pow(t5y / torch.exp(log_scale), torch.exp(log_shape))
                )
                score = 1.0 - surv
                score.backward()
        finally:
            h1.remove()
            h2.remove()

        tokens = self._activations.detach()   # (1, N, C)
        grads  = self._gradients              # (1, N, C)
        H_tok, W_tok = self._spatial_size

        # Channel importance: mean gradient over all N spatial positions
        # Spatial gradient is uniform due to avgpool, but channel gradient varies
        channel_weights = grads.abs().mean(dim=1).squeeze(0)   # (C,)

        # Weight each channel by its task importance
        # tokens: (N, C), channel_weights: (C,) → broadcast over N
        weighted = tokens.squeeze(0) * channel_weights.unsqueeze(0)  # (N, C)

        # Reshape to (C, N) for SVD
        flat = weighted.permute(1, 0).float().cpu()    # (C, N)

        # Centre along the spatial dimension (PCA, not plain SVD):
        # subtracts the mean token — removes the "average CT appearance"
        # shared across all positions, so the first PC captures spatially
        # distinctive variation rather than background magnitude.
        flat = flat - flat.mean(dim=1, keepdim=True)

        _, _, Vt = torch.linalg.svd(flat, full_matrices=False)
        cam_flat = Vt[0].numpy()                       # (N,) first right singular vector

        # SVD sign is arbitrary — flip so dominant direction is positive
        if cam_flat.mean() < 0:
            cam_flat = -cam_flat

        cam = cam_flat.reshape(H_tok, W_tok)
        cam = np.maximum(cam, 0)

        # Upsample to original image resolution
        _, _, H, W = image_tensor.shape
        cam = zoom(cam, (H / H_tok, W / W_tok), order=1)

        img_np = img.squeeze(0).permute(1, 2, 0).detach().cpu().numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min() + 1e-8)

        # Body mask: suppress background (air) regions.
        # Background pixels are near-black in the normalised image; they cannot
        # be clinically relevant and cause DaViT's high-contrast body boundary
        # to dominate the first PC. Soft mask fades the transition smoothly.
        from scipy.ndimage import gaussian_filter
        body_mask = (img_np[:, :, 0] > 0.05).astype(np.float32)
        body_mask = gaussian_filter(body_mask, sigma=6)
        cam = cam * body_mask

        # Normalise to [0, 1] after masking
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        return cam, img_np


def visualize_eigencam(image_tensor, cam_2d, img_np, pid, output_dir, alpha=0.55):
    """
    Save a 3-panel figure: original | overlay | standalone heatmap.

    Args:
        image_tensor: FloatTensor (1, C, H, W).
        cam_2d:       np.ndarray (H, W) from DaViTEigenCAM.compute().
        img_np:       np.ndarray (H, W, C) normalised image.
        pid:          Patient ID string.
        output_dir:   Directory to save images.
        alpha:        Overlay opacity.
    """
    os.makedirs(output_dir, exist_ok=True)

    display = img_np[:, :, 0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(display, cmap='gray')
    axes[0].set_title('Input image', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(display, cmap='gray')
    axes[1].imshow(cam_2d, cmap='jet', alpha=alpha, vmin=0, vmax=1)
    axes[1].set_title('Gradient-weighted EigenCAM overlay', fontsize=12)
    axes[1].axis('off')

    im = axes[2].imshow(cam_2d, cmap='jet', vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title('Saliency map', fontsize=12)
    axes[2].axis('off')

    fig.suptitle(
        f'Gradient-weighted EigenCAM (DaViT stage 2, 14×14) — PID {pid}',
        fontsize=14
    )
    plt.tight_layout()

    out_path = os.path.join(output_dir, f'eigencam_pid_{pid}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[SAVED] {out_path}')
    return out_path

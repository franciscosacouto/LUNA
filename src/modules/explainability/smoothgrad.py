import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import gaussian_filter


class DaViTSaliency:
    """
    Input gradient saliency for MedImageInsights' DaViT encoder.

    Why not GradCAM at the last block?
    DaViT ends with global average pooling, which distributes gradients
    uniformly across all spatial tokens — every position gets the exact
    same gradient, so a feature-map GradCAM map is flat.

    Input gradient saliency instead computes ∂output/∂input_pixels directly.
    The gradient flows backward through DaViT's Conv2d layers (ConvEmbed),
    which have local receptive fields and produce spatially varied sensitivity.

    Method: SmoothGrad — average over N forward/backward passes with small
    Gaussian noise added to the input. This reduces noise and sharpens edges
    compared to a single-pass gradient map.

    Usage:
        explainer = DaViTSaliency(system_model)
        saliency = explainer.compute(image_tensor, target='scale')
        visualize_saliency(image_tensor, saliency, pid='100913', output_dir='results/explainability')
    """

    def __init__(self, system_model, n_smooth=20, noise_level=0.1):
        """
        Args:
            system_model:  EncoderDecoderSystem — trained Lightning module.
            n_smooth:      Number of noisy forward passes for SmoothGrad.
            noise_level:   Std of Gaussian noise as a fraction of the input range.
        """
        self.model = system_model
        self.n_smooth = n_smooth
        self.noise_level = noise_level

    def compute(self, image_tensor, target='scale'):
        """
        Compute a 2D spatial saliency map via SmoothGrad.

        Args:
            image_tensor: FloatTensor (1, C, H, W).
            target: 'scale' → Weibull log_scale (param 0);
                    'shape' → Weibull log_shape (param 1).

        Returns:
            saliency_2d: np.ndarray (H, W) normalised saliency map.
        """
        assert image_tensor.shape[0] == 1, "Run one image at a time."
        target_idx = 0 if target == 'scale' else 1

        self.model.eval()
        device = next(self.model.parameters()).device
        img = image_tensor.float().to(device)

        # Noise std scaled to the image's value range
        img_range = img.max() - img.min()
        sigma = (self.noise_level * img_range).item()

        accumulated = torch.zeros_like(img)

        for _ in range(self.n_smooth):
            noisy = img + torch.randn_like(img) * sigma
            noisy = noisy.detach().requires_grad_(True)

            with torch.enable_grad():
                log_params = self.model({'image': noisy})
                score = log_params[0, target_idx]
                score.backward()

            accumulated += noisy.grad.abs()

        # Average gradient across passes, then reduce channels
        avg_grad = (accumulated / self.n_smooth).squeeze(0)   # (C, H, W)
        saliency_2d = avg_grad.max(dim=0).values.detach().cpu().numpy()  # (H, W)

        # Light Gaussian smoothing to remove speckle noise
        saliency_2d = gaussian_filter(saliency_2d, sigma=3)

        # Normalise to [0, 1]
        saliency_2d = (saliency_2d - saliency_2d.min()) / (saliency_2d.max() - saliency_2d.min() + 1e-8)
        return saliency_2d


def visualize_saliency(image_tensor, saliency_2d, pid, output_dir, alpha=0.55):
    """
    Save a 3-panel figure: original | overlay | standalone heatmap.

    Args:
        image_tensor:  FloatTensor (1, C, H, W).
        saliency_2d:   np.ndarray (H, W) from DaViTSaliency.compute().
        pid:           Patient ID string for filename labelling.
        output_dir:    Directory to save images.
        alpha:         Heatmap overlay opacity.
    """
    os.makedirs(output_dir, exist_ok=True)

    img = image_tensor.squeeze(0).cpu().numpy()  # (C, H, W)
    display = img[0]                              # first channel for display
    display_norm = (display - display.min()) / (display.max() - display.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(display_norm, cmap='gray')
    axes[0].set_title('Input image', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(display_norm, cmap='gray')
    axes[1].imshow(saliency_2d, cmap='jet', alpha=alpha, vmin=0, vmax=1)
    axes[1].set_title('Saliency overlay', fontsize=12)
    axes[1].axis('off')

    im = axes[2].imshow(saliency_2d, cmap='jet', vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title('Saliency map', fontsize=12)
    axes[2].axis('off')

    fig.suptitle(f'Input gradient saliency (Weibull scale) — PID {pid}', fontsize=14)
    plt.tight_layout()

    out_path = os.path.join(output_dir, f'smoothgrad_pid_{pid}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[SAVED] {out_path}')
    return out_path

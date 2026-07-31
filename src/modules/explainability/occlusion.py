"""
Occlusion Sensitivity for MedImageInsights (DaViT backbone).

Reference:
    Zeiler, M. D., & Fergus, R. (2014).
    Visualizing and Understanding Convolutional Networks.
    ECCV 2014.  https://arxiv.org/abs/1311.5308

Why occlusion works where GradCAM and EigenCAM fail here:
    - GradCAM/SmoothGrad: gradients through global avgpool are near-zero or uniform.
    - EigenCAM: task-agnostic PCA highlights body boundary, not pathology.
    - Occlusion: directly measures prediction sensitivity by blocking image regions.
      No gradients, no architecture assumptions. If occluding a patch changes the
      5-year death probability, that patch mattered to the prediction.

Algorithm:
    For each spatial position (i, j) on a strided grid:
        1. Replace the patch centred at (i, j) with the image mean (neutral value).
        2. Run a single forward pass → get imaging_prob_5y.
        3. Sensitivity[i, j] = |original_prob - occluded_prob|
    Upsample sensitivity map to original image resolution.

Patch size and stride are the main hyperparameters:
    - Larger patch: coarser but faster.
    - Smaller stride: finer but more forward passes.
    Defaults (patch=32, stride=16) give a 13×13 grid = 169 forward passes for 224×224.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.ndimage import zoom
from torchsurv.loss import weibull


class OcclusionSensitivity:
    """
    Occlusion sensitivity map for the DaViT survival model.

    Scores each image patch by how much occluding it changes
    P(death before 5 years) — the actual clinical outcome.
    """

    def __init__(self, system_model, patch_size=32, stride=16):
        """
        Args:
            system_model: EncoderDecoderSystem — trained Lightning module.
            patch_size:   Side length of the occlusion patch in pixels.
            stride:       Step size between patch centres in pixels.
        """
        self.model = system_model
        self.patch_size = patch_size
        self.stride = stride
        self._t5y = torch.tensor(1825.0 / 2786.0)

    @torch.no_grad()
    def _prob_5y(self, image_tensor):
        """Run one forward pass and return P(death before 5y) as a scalar."""
        log_params = self.model({'image': image_tensor})   # (1, 2)
        surv = weibull.survival_function_weibull(log_params, self._t5y.to(log_params.device))
        return (1.0 - surv).item()

    def compute(self, image_tensor):
        """
        Compute the occlusion sensitivity map.

        Args:
            image_tensor: FloatTensor (1, C, H, W).

        Returns:
            sensitivity: np.ndarray (H, W) normalised to [0, 1].
                         High values = occluding this region changes the
                         survival prediction the most.
        """
        assert image_tensor.shape[0] == 1, "Run one image at a time."

        self.model.eval()
        device = next(self.model.parameters()).device
        img = image_tensor.float().to(device)
        self._t5y = self._t5y.to(device)

        _, C, H, W = img.shape
        occlusion_value = img.mean().item()   # neutral fill = image mean

        # Baseline probability with unoccluded image
        baseline_prob = self._prob_5y(img)

        # Grid of patch centre positions
        positions_h = range(0, H, self.stride)
        positions_w = range(0, W, self.stride)
        grid_h = len(positions_h)
        grid_w = len(positions_w)

        sensitivity_grid = np.zeros((grid_h, grid_w), dtype=np.float32)

        half = self.patch_size // 2
        total = grid_h * grid_w
        print(f'Running {total} forward passes (patch={self.patch_size}, stride={self.stride})...')

        for gi, ci in enumerate(positions_h):
            for gj, cj in enumerate(positions_w):
                occluded = img.clone()
                r0, r1 = max(0, ci - half), min(H, ci + half)
                c0, c1 = max(0, cj - half), min(W, cj + half)
                occluded[:, :, r0:r1, c0:c1] = occlusion_value

                occluded_prob = self._prob_5y(occluded)
                sensitivity_grid[gi, gj] = abs(baseline_prob - occluded_prob)

        # Upsample to original image resolution
        scale_h = H / grid_h
        scale_w = W / grid_w
        sensitivity = zoom(sensitivity_grid, (scale_h, scale_w), order=1)

        # Normalise to [0, 1]
        sensitivity = (sensitivity - sensitivity.min()) / (sensitivity.max() - sensitivity.min() + 1e-8)

        print(f'Baseline prob_5y: {baseline_prob:.4f}')
        print(f'Max sensitivity delta: {sensitivity_grid.max():.4f}')
        return sensitivity, baseline_prob


def visualize_occlusion(image_tensor, sensitivity, baseline_prob, pid, output_dir, alpha=0.55):
    """
    Save a 3-panel figure: original | occlusion overlay | standalone heatmap.

    Args:
        image_tensor:   FloatTensor (1, C, H, W).
        sensitivity:    np.ndarray (H, W) from OcclusionSensitivity.compute().
        baseline_prob:  float — model's P(death before 5y) for this patient.
        pid:            Patient ID string.
        output_dir:     Directory to save images.
        alpha:          Overlay opacity.
    """
    os.makedirs(output_dir, exist_ok=True)

    img = image_tensor.squeeze(0).cpu().numpy()   # (C, H, W)
    display = img[0]
    display_norm = (display - display.min()) / (display.max() - display.min() + 1e-8)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(display_norm, cmap='gray')
    axes[0].set_title('Input image', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(display_norm, cmap='gray')
    axes[1].imshow(sensitivity, cmap='jet', alpha=alpha, vmin=0, vmax=1)
    axes[1].set_title('Occlusion overlay', fontsize=12)
    axes[1].axis('off')

    im = axes[2].imshow(sensitivity, cmap='jet', vmin=0, vmax=1)
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].set_title('Sensitivity map', fontsize=12)
    axes[2].axis('off')

    fig.suptitle(
        f'Occlusion Sensitivity (Zeiler & Fergus, ECCV 2014) — PID {pid} '
        f'| P(death<5y) = {baseline_prob:.3f}',
        fontsize=13
    )
    plt.tight_layout()

    out_path = os.path.join(output_dir, f'occlusion_pid_{pid}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'[SAVED] {out_path}')
    return out_path

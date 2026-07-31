"""
AOPC — Area Over the Perturbation Curve.

Reference:
    Samek, W., et al. (2017).
    Evaluating the Visualization of What a Deep Neural Network Has Learned.
    IEEE TNNLS 2017.  https://arxiv.org/abs/1509.06321

What it measures:
    A saliency map claims "these pixels matter most."  AOPC tests that claim
    by removing pixels in order of their saliency score and measuring how fast
    the model's output (P(death<5y)) drops.

    If the map is faithful, removing the top-k pixels should cause a steep drop.
    A random ordering is used as the baseline — any useful method must beat it.

Algorithm:
    1. Sort all pixels by saliency descending.
    2. At each step k ∈ {1%, 2%, …, max_fraction%}:
           mask top-k pixels with the image mean.
           delta_k = f(x_original) - f(x_masked_k)
    3. AOPC = mean(delta_k)   — area under the perturbation curve.

    Higher AOPC = method correctly identified the pixels that drive the prediction.

Usage:
    evaluator = AOPC(system_model, steps=50, max_fraction=0.5)
    results = evaluator.compute(image_tensor, {
        'SmoothGrad': smoothgrad_map,
        'GradCAM':    gradcam_map,
        'EigenCAM':   eigencam_map,
        'Random':     None,     # None → random ordering baseline
    })
    evaluator.plot(results, pid='108766', output_dir='results/explainability')
    for name, r in results.items():
        print(f'{name:12s}  AOPC = {r["aopc"]:.4f}')
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import os


class AOPC:
    """
    Evaluates saliency maps by progressively occluding pixels in order
    of importance and measuring the resulting drop in P(death<5y).
    """

    def __init__(self, system_model, steps: int = 50, max_fraction: float = 0.5):
        """
        Args:
            system_model:  EncoderDecoderSystem — trained Lightning module.
            steps:         Number of occlusion steps (evenly spaced from
                           1/steps to max_fraction).
            max_fraction:  Maximum fraction of pixels to occlude (default 0.5).
        """
        self.model = system_model
        self.steps = steps
        self.max_fraction = max_fraction
        self._t5y = torch.tensor(1825.0 / 2786.0)

    @torch.no_grad()
    def _prob_5y(self, image_tensor):
        log_params = self.model({'image': image_tensor})
        log_scale, log_shape = log_params[0, 0], log_params[0, 1]
        t5y = self._t5y.to(log_params.device)
        surv = torch.exp(-torch.pow(t5y / torch.exp(log_scale), torch.exp(log_shape)))
        return (1.0 - surv).item()

    def compute(self, image_tensor, saliency_maps: dict) -> dict:
        """
        Compute AOPC for each saliency map.

        Args:
            image_tensor:  FloatTensor (1, C, H, W).
            saliency_maps: dict[str, np.ndarray | None].
                           Map name → (H, W) saliency array in [0, 1].
                           Pass None as value for a random-ordering baseline.

        Returns:
            dict[str, dict] with keys:
                'fractions'  np.ndarray  — x-axis (fraction of pixels removed)
                'deltas'     np.ndarray  — y-axis (f_orig - f_masked at each step)
                'aopc'       float       — mean delta (scalar summary)
        """
        assert image_tensor.shape[0] == 1, "Run one image at a time."

        self.model.eval()
        device = next(self.model.parameters()).device
        img = image_tensor.float().to(device)
        self._t5y = self._t5y.to(device)

        _, C, H, W = img.shape
        n_pixels = H * W
        fill_value = img.mean().item()

        baseline = self._prob_5y(img)

        # Fraction steps: 1/steps, 2/steps, …, max_fraction
        fractions = np.linspace(1.0 / self.steps, self.max_fraction, self.steps)

        results = {}
        for name, saliency in saliency_maps.items():
            print(f'  AOPC [{name}] — {self.steps} forward passes...')

            # Sort pixel indices by importance (descending)
            if saliency is None:
                flat_order = np.random.permutation(n_pixels)
            else:
                flat_saliency = saliency.flatten()   # (H*W,)
                flat_order = np.argsort(flat_saliency)[::-1]  # most important first

            deltas = np.zeros(self.steps, dtype=np.float32)
            for step_i, frac in enumerate(fractions):
                n_mask = int(frac * n_pixels)
                top_indices = flat_order[:n_mask]

                # Build mask: 1 = occlude, 0 = keep
                mask = np.zeros(n_pixels, dtype=np.float32)
                mask[top_indices] = 1.0
                mask_2d = torch.from_numpy(mask.reshape(1, 1, H, W)).to(device)

                occluded = img * (1.0 - mask_2d) + fill_value * mask_2d
                deltas[step_i] = baseline - self._prob_5y(occluded)

            results[name] = {
                'fractions': fractions,
                'deltas':    deltas,
                'aopc':      float(deltas.mean()),
            }

        return results

    def plot(self, results: dict, pid: str, output_dir: str, baseline_prob: float = None):
        """
        Save the perturbation curves for all methods on one figure.

        Args:
            results:       Output of compute().
            pid:           Patient ID string.
            output_dir:    Directory to save figure.
            baseline_prob: Optional — P(death<5y) shown in title if provided.
        """
        os.makedirs(output_dir, exist_ok=True)

        fig, ax = plt.subplots(figsize=(8, 5))

        # Sort by AOPC descending so the legend reads top-to-bottom by quality
        sorted_items = sorted(results.items(), key=lambda x: x[1]['aopc'], reverse=True)

        colors = plt.cm.tab10.colors
        for i, (name, r) in enumerate(sorted_items):
            style = '--' if name == 'Random' else '-'
            lw    = 1.5 if name == 'Random' else 2.0
            label = f"{name}  (AOPC = {r['aopc']:.4f})"
            ax.plot(r['fractions'] * 100, r['deltas'],
                    linestyle=style, linewidth=lw,
                    color=colors[i % len(colors)], label=label)

        ax.axhline(0, color='black', linewidth=0.8, linestyle=':')
        ax.set_xlabel('Pixels removed (%)', fontsize=12)
        ax.set_ylabel('f(x) − f(x_masked)', fontsize=12)
        ax.legend(fontsize=10, loc='upper left')
        ax.grid(True, alpha=0.3)

        title = f'AOPC — PID {pid}'
        if baseline_prob is not None:
            title += f'  |  P(death<5y) = {baseline_prob:.3f}'
        ax.set_title(title, fontsize=13)

        plt.tight_layout()
        out_path = os.path.join(output_dir, f'aopc_pid_{pid}.png')
        plt.savefig(out_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f'[SAVED] {out_path}')
        return out_path

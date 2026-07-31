import torch
import torch.nn as nn

class MedicalVisionEncoder(nn.Module):
    def __init__(self, vision_backbone):
        super().__init__()

        if vision_backbone is None:
            raise ValueError(
                "vision_backbone is None — no encoder was loaded. "
                "Check that image_encoder in your config matches a name handled by get_encoders()."
            )

        # Try to unwrap known nested structures (e.g. MedImageInsights, CT-CLIP).
        # If the inner attribute resolves to None (some HF models have image_encoder=None
        # as a placeholder), fall back to using the full backbone as-is.
        resolved = None
        if hasattr(vision_backbone, 'model') and hasattr(vision_backbone.model, 'image_encoder'):
            resolved = vision_backbone.model.image_encoder
        elif hasattr(vision_backbone, 'image_encoder'):
            resolved = vision_backbone.image_encoder

        self.vision_encoder = resolved if resolved is not None else vision_backbone

    def forward(self, images):
        v_out = self.vision_encoder(images)

        # Priority: pooler_output → CLS token (last_hidden_state[:, 0, :]) → raw output.
        # pooler_output can be present but None on some HF ViT variants (e.g. DINOv3),
        # so we check both existence and non-None before using it.
        if hasattr(v_out, "pooler_output") and v_out.pooler_output is not None:
            img_emb = v_out.pooler_output
        elif hasattr(v_out, "last_hidden_state"):
            img_emb = v_out.last_hidden_state[:, 0, :]  # CLS token
        else:
            img_emb = v_out

        if isinstance(img_emb, (list, tuple)):
            img_emb = img_emb[0][:, 0, :]

        return img_emb.view(img_emb.size(0), -1)
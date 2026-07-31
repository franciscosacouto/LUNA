import torch
import torch.nn as nn


class IntermediateFusionModule(nn.Module):
    """
    Intermediate fusion via learnable CLS-token cross-modal transformer.

    Each active modality is projected to `fusion_dim` and treated as one
    token in a shared sequence. A TransformerEncoder lets the modalities
    attend to each other before the survival head; the CLS token collects
    the fused context.

    Backbone weights (vision_net, text_net) live inside this module so the
    system can selectively freeze them while keeping the projections and
    transformer always trainable (they are randomly initialized, not pre-trained).

    Device note: projection Linear layers are created on first forward using the
    input feature's device, so the module works correctly even when the backbone
    was pre-loaded on GPU before the rest of the module was constructed.
    """

    def __init__(
        self,
        vision_net,
        text_net,
        config,
        fusion_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.vision_net = vision_net
        self.text_net = text_net
        self.config = config
        self.fusion_dim = fusion_dim

        # Projections are built lazily on the first forward pass so their device
        # matches the backbone output device automatically.  ModuleDict ensures
        # PyTorch registers them as proper submodules (parameters tracked, .to()
        # works, deepcopy works).
        self._projections = nn.ModuleDict()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=n_heads,
            dim_feedforward=fusion_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,  # Pre-LN stabilises training with small token counts
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(fusion_dim)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, fusion_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    # ------------------------------------------------------------------
    # Parameter partitioning — used by IntermediateFusionSystem to apply
    # different freeze / lr policies to backbone vs. fusion components.
    # ------------------------------------------------------------------

    def backbone_parameters(self):
        params = []
        if self.vision_net is not None:
            params += list(self.vision_net.parameters())
        if self.text_net is not None:
            params += list(self.text_net.parameters())
        return params

    def fusion_parameters(self):
        """Projections + transformer + CLS token — always trainable."""
        backbone_ids = {id(p) for p in self.backbone_parameters()}
        return [p for p in self.parameters() if id(p) not in backbone_ids]

    # ------------------------------------------------------------------

    def _ensure_projections(self, raw_features: dict):
        """
        Build a Linear projection for each modality on first call.
        Subsequent calls are a no-op (names already in _projections).
        Also moves transformer/norm/cls_token to the features' device on first build.
        """
        first_build = len(self._projections) == 0
        for name, feat in raw_features.items():
            if name not in self._projections:
                self._projections[name] = nn.Linear(feat.shape[-1], self.fusion_dim).to(feat.device)

        if first_build and self._projections:
            target_device = next(iter(raw_features.values())).device
            self.transformer = self.transformer.to(target_device)
            self.norm = self.norm.to(target_device)
            self.cls_token.data = self.cls_token.data.to(target_device)

    def forward(self, inputs, tokenizer=None):
        raw_features = {}

        if 'image' in inputs and getattr(self.config, 'image', False):
            raw_features['image'] = self.vision_net(inputs['image'])

        if 'text' in inputs and getattr(self.config, 'text', False):
            raw_features['text'] = self.text_net(inputs['text'], tokenizer)

        if 'tabular' in inputs and getattr(self.config, 'tabular', False):
            # Ensure float32 — tabular data from CSV is sometimes float64
            raw_features['tabular'] = inputs['tabular'].float()

        if not raw_features:
            raise ValueError("No active modality found in inputs.")

        self._ensure_projections(raw_features)

        tokens = [self._projections[name](feat) for name, feat in raw_features.items()]

        if len(tokens) == 1:
            return self.norm(tokens[0])

        B = tokens[0].shape[0]
        cls = self.cls_token.expand(B, -1, -1)                          # (B, 1, F)
        seq = torch.cat([cls] + [t.unsqueeze(1) for t in tokens], dim=1)  # (B, 1+M, F)

        fused = self.transformer(seq)                                    # (B, 1+M, F)
        return self.norm(fused[:, 0, :])                                 # CLS output (B, F)

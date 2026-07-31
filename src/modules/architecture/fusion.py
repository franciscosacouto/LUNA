import torch
import torch.nn as nn


class GatedAttentionPool(nn.Module):
    """Gated-attention MIL pooling (Ilse et al., 2018).

    Scores each scan in a patient's bag and returns a softmax-weighted sum, so
    every scan contributes but the model can emphasise the informative ones
    (e.g. a later screening round showing progression). LazyLinear infers the
    vision feature dimension on the first forward pass.
    """
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.attention_V = nn.LazyLinear(hidden_dim)
        self.attention_U = nn.LazyLinear(hidden_dim)
        self.attention_w = nn.Linear(hidden_dim, 1)

    def forward(self, feats, bag_sizes):
        # feats: [total_scans, D], bag_sizes: [B] summing to total_scans
        gated = torch.tanh(self.attention_V(feats)) * torch.sigmoid(self.attention_U(feats))
        scores = self.attention_w(gated)  # [total_scans, 1]

        pooled = []
        offset = 0
        for n in bag_sizes.tolist():
            f = feats[offset:offset + n]                            # [n, D]
            a = torch.softmax(scores[offset:offset + n], dim=0)     # [n, 1]
            pooled.append((a * f).sum(dim=0))                       # [D]
            offset += n
        return torch.stack(pooled, dim=0)                           # [B, D]


class MultiModalFusionModule(nn.Module):
    def __init__(self, vision_net, text_net, config):
        super().__init__()
        self.vision_net = vision_net
        self.text_net = text_net
        self.config = config
        # Pool a patient's multiple scans into one feature vector before fusion
        self.vision_pool = GatedAttentionPool() if getattr(config, 'image', False) else None

    def forward(self, inputs, tokenizer=None):
        features = []

        if 'image' in inputs and getattr(self.config, 'image', False):
            img_feats = self.vision_net(inputs['image'])   # [total_scans, D]
            bag_sizes = inputs.get('bag_sizes')
            if bag_sizes is not None:
                img_feats = self.vision_pool(img_feats, bag_sizes)  # [B, D]
            features.append(img_feats)

        if 'text' in inputs and getattr(self.config, 'text', False):
            features.append(self.text_net(inputs['text'], tokenizer))

        if 'tabular' in inputs and getattr(self.config, 'tabular', False):
            features.append(inputs['tabular'])

        return torch.cat(features, dim=1) if len(features) > 1 else features[0]

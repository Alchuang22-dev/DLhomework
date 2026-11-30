import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

@torch.no_grad()
def build_edges(residue_index, prior_logits, mode='predicted', k=8):
    """Return directed row-index pairs for sequence and optional predicted edges."""
    gap = (residue_index[:, None] - residue_index[None, :]).abs()
    adjacency = gap == 1
    if mode == 'predicted':
        contact = prior_logits.softmax(dim=-1)[..., :5].sum(dim=-1)
        # Stable sorting retains the original sequence order when scores tie.
        order = residue_index.argsort()
        eligible = gap[:, order] >= 6
        scores = contact[:, order].masked_fill(~eligible, -torch.inf)
        chosen = order[scores.argsort(dim=1, descending=True, stable=True)[:, :k]]
        predicted = torch.zeros_like(adjacency)
        predicted.scatter_(1, chosen, gap.gather(1, chosen) >= 6)
        adjacency |= predicted | predicted.T
    elif mode != 'sequence':
        raise ValueError(mode)
    return adjacency.nonzero().T.contiguous()

class MessagePassingLayer(nn.Module):

    def __init__(self):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(68, 32), nn.ReLU(), nn.Linear(32, 32))
        self.update = nn.Linear(64, 32)

    def forward(self, h, edge_index, e):
        """Update each node using its mean incoming message."""
        sender, receiver = edge_index
        messages = self.message(torch.cat((h[sender], h[receiver], e), dim=1))
        total = torch.zeros_like(h).index_add(0, receiver, messages)
        degree = torch.bincount(receiver, minlength=h.size(0)).clamp_min(1)
        mean = total / degree[:, None]
        return h + F.relu(self.update(torch.cat((h, mean), dim=1)))

class PairHead(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(80, 32), nn.ReLU(), nn.Linear(32, 16))

    def forward(self, hi, hj, prior):
        """Add an endpoint-symmetric correction to the prior logits."""
        features = torch.cat((hi + hj, (hi - hj).abs(), prior), dim=1)
        return prior + self.net(features)

class DistanceGNN(nn.Module):

    def __init__(self):
        super().__init__()
        self.node = nn.Linear(21, 32)
        self.layers = nn.ModuleList([MessagePassingLayer(), MessagePassingLayer()])
        self.head = PairHead()

    def encode(self, a, edge_index, e):
        h = F.relu(self.node(a))
        for layer in self.layers:
            h = layer(h, edge_index, e)
        return h

    def decode(self, h, pairs, prior_for_pairs):
        i, j = pairs.T
        return self.head(h[i], h[j], prior_for_pairs)

    def forward(self, a, edge_index, e, pairs, prior_for_pairs):
        return self.decode(self.encode(a, edge_index, e), pairs, prior_for_pairs)

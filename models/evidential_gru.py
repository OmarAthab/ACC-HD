"""
evidential_gru.py
=================
GRU backbone + evidential (Dirichlet) head: the "Evidential head (ablation)"
comparator of Table 4. It is NOT the proposed method; ACC-HD uses the shared
cross-entropy GRU (baselines/uq_baselines.py) with the calibration guard,
per-class conformal sets and the decision policy.

This file only builds the model and its loss; training and evaluation run through
the same procedure as every other method (experiments/run_all.py,
experiments/revision_table4.py).
"""

import torch.nn as nn

from models.backbone import GRUBackbone
from models.heads import EvidentialHead, edl_loss


class EvidentialGRU(nn.Module):
    """GRU backbone + evidential head. Forward returns Dirichlet alpha."""

    def __init__(self, num_features, num_classes, hidden_size=64, dropout=0.2):
        super().__init__()
        self.backbone = GRUBackbone(num_features, hidden_size, dropout=dropout)
        self.head = EvidentialHead(hidden_size, num_classes)

    def forward(self, x):
        return self.head(self.backbone(x))        # alpha (batch, num_classes)


def build_evidential(num_features, num_classes, hidden_size=64, dropout=0.2):
    """Return (model, loss_fn, edl_flag) for the evidential ablation.

    loss_fn(alpha, target, epoch) -> scalar (edl_loss handles KL annealing).
    """
    model = EvidentialGRU(num_features, num_classes, hidden_size, dropout)

    def loss_fn(alpha, target, epoch):
        return edl_loss(alpha, target, epoch)

    return model, loss_fn, True                    # edl_flag = True

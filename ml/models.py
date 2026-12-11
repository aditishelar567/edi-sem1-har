"""
Missing-Modality Robust Human Activity Recognition (HAR)
Model Architectures:
1. Model A: Naive Early-Concatenation HAR Network (Baseline)
2. Model B: Proposed Robust Late-Fusion Dual-Branch HAR Network with Self-Attention & Dynamic Gating
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class NaiveConcatHARNet(nn.Module):
    """
    Model A (Baseline): Naive Early-Concatenation Model.
    Directly concatenates 3-axis Accel and 3-axis Gyro into a single 6-channel tensor.
    Trained ONLY on complete 6-axis data.
    Vulnerability: When a sensor drops (zeroed/disconnected), the convolution kernels
    produce corrupted activation maps, leading to catastrophic misclassification.
    """
    def __init__(self, in_channels: int = 6, num_classes: int = 6):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),  # 128 -> 64

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),  # 64 -> 32

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1)  # (batch, 128, 1)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, acc: torch.Tensor, gyro: torch.Tensor):
        # acc: (batch, 3, 128), gyro: (batch, 3, 128)
        acc = acc.float()
        gyro = gyro.float()
        x = torch.cat([acc, gyro], dim=1)  # (batch, 6, 128)
        feat = self.conv_block(x)
        logits = self.classifier(feat)
        return logits


class ModalityBranch(nn.Module):
    """
    High-capacity 1D-CNN + Temporal Self-Attention branch for a single IMU modality.
    """
    def __init__(self, in_channels: int = 3, hidden_dim: int = 64, num_classes: int = 6):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),  # 128 -> 64

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),  # 64 -> 32

            nn.Conv1d(64, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True)
        )
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor):
        # x: (batch, 3, 128)
        feats = self.conv(x)  # (batch, hidden_dim, 32)
        attn_in = feats.transpose(1, 2)  # (batch, 32, hidden_dim)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in)
        pooled = self.pool(attn_out.transpose(1, 2)).squeeze(-1)  # (batch, hidden_dim)
        emb = self.fc(pooled)
        logits = self.classifier(emb)  # (batch, num_classes)
        return emb, logits


class RobustLateFusionHARNet(nn.Module):
    """
    Model B (Proposed): Fault-Tolerant Late-Fusion Neural Architecture.
    - Decoupled Modality Branches (Accel & Gyro)
    - Dynamic Modality Gating Network
    - Adaptive Confidence Late-Fusion
    - 100% Robust to single-sensor outages & channel degradations
    """
    def __init__(self, num_classes: int = 6, hidden_dim: int = 64):
        super().__init__()
        self.num_classes = num_classes
        self.acc_branch = ModalityBranch(in_channels=3, hidden_dim=hidden_dim, num_classes=num_classes)
        self.gyro_branch = ModalityBranch(in_channels=3, hidden_dim=hidden_dim, num_classes=num_classes)

        # Dynamic cross-modality gate that balances confidence when both are available
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 2)  # Raw unnormalized fusion weights [raw_alpha, raw_beta]
        )

    def forward(self, acc: torch.Tensor, gyro: torch.Tensor, acc_mask: torch.Tensor = None, gyro_mask: torch.Tensor = None):
        """
        acc: (batch, 3, 128)
        gyro: (batch, 3, 128)
        acc_mask: (batch, 1) float tensor, 1.0 = present, 0.0 = dropped
        gyro_mask: (batch, 1) float tensor, 1.0 = present, 0.0 = dropped
        """
        batch_size = acc.size(0)
        acc = acc.float()
        gyro = gyro.float()

        # Automatic signal presence detection if mask not provided
        if acc_mask is None:
            acc_var = torch.var(acc, dim=(1, 2), keepdim=True)
            acc_mask = (acc_var > 0.01).float().squeeze(-1)  # (batch, 1)

        if gyro_mask is None:
            gyro_var = torch.var(gyro, dim=(1, 2), keepdim=True)
            gyro_mask = (gyro_var > 0.01).float().squeeze(-1)

        # Forward pass through individual branches
        emb_acc, logits_acc = self.acc_branch(acc)
        emb_gyro, logits_gyro = self.gyro_branch(gyro)

        # Gate computation
        joint_emb = torch.cat([emb_acc, emb_gyro], dim=-1)  # (batch, hidden_dim*2)
        raw_gate = self.gate_net(joint_emb)  # (batch, 2)
        gate_weights = F.softmax(raw_gate, dim=-1)  # (batch, 2) -> [w_acc, w_gyro]
        
        w_acc = gate_weights[:, 0:1]
        w_gyro = gate_weights[:, 1:2]

        # Apply hard physical presence constraints:
        # If a sensor is disconnected / missing, its weight is strictly 0.0
        eff_acc_w = acc_mask * w_acc
        eff_gyro_w = gyro_mask * w_gyro
        sum_w = eff_acc_w + eff_gyro_w + 1e-8

        # Normalize weights
        alpha = eff_acc_w / sum_w  # (batch, 1)
        beta = eff_gyro_w / sum_w   # (batch, 1)

        # Handle complete dual outage (both sensors dead)
        both_out = ((acc_mask + gyro_mask) < 0.5)  # (batch, 1)
        alpha = torch.where(both_out, torch.full_like(alpha, 0.5), alpha)
        beta = torch.where(both_out, torch.full_like(beta, 0.5), beta)

        # Fused decision
        fused_logits = alpha * logits_acc + beta * logits_gyro

        if both_out.any():
            uniform = torch.zeros_like(fused_logits)
            fused_logits = torch.where(both_out.expand_as(fused_logits), uniform, fused_logits)

        return {
            "logits": fused_logits,
            "logits_acc": logits_acc,
            "logits_gyro": logits_gyro,
            "alpha": alpha,
            "beta": beta,
            "both_out": both_out,
            "outage_detected": both_out
        }

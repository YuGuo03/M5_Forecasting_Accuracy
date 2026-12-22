"""因果残差网络和 Tweedie 损失，保留原检查点的参数名称。"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import FUT, N_CH


class CausalConv(nn.Module):
    """左填充的因果卷积，输出长度与输入一致。"""

    def __init__(self, cin, cout, kernel=3, dilation=1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.pad, 0)))


class ResBlock(nn.Module):
    def __init__(self, cin, cout, dilation, kernel=3, dropout=0.1):
        super().__init__()
        self.conv1 = CausalConv(cin, cout, kernel, dilation)
        self.conv2 = CausalConv(cout, cout, kernel, dilation)
        self.norm1 = nn.BatchNorm1d(cout)
        self.norm2 = nn.BatchNorm1d(cout)
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.norm1(self.conv1(x))))
        h = self.drop(F.gelu(self.norm2(self.conv2(h))))
        return F.gelu(h + self.proj(x))


class TCN(nn.Module):
    """输入 (B, 42, 393) → 输出 (B, 28) 的原始量级预测。"""

    def __init__(self, n_ch=N_CH, hidden=64, dropout=0.3, dilations=(1, 2, 4, 8, 16, 32, 64, 128)):
        super().__init__()
        self.blocks = nn.ModuleList()
        cin = n_ch
        for d in dilations:
            self.blocks.append(ResBlock(cin, hidden, d, dropout=dropout))
            cin = hidden
        self.head = nn.Conv1d(hidden, 1, 1)

    def forward(self, x, scale):
        for b in self.blocks:
            x = b(x)
        out = self.head(x[:, :, -FUT:]).squeeze(1)        # (B, 28)
        return F.softplus(out) * scale[:, None]           # 还原到真实量级


def tweedie_loss(y, mu, p=1.1, eps=1e-6, reduction="mean"):
    """Tweedie deviance（p=1.1），直接作用在原始销量量级。

    reduction="none" 时返回每个样本的损失（用于按样本加权）。
    """
    mu = mu.clamp_min(eps)
    y = y.clamp_min(0.0)
    a = torch.pow(y, 2 - p) / ((1 - p) * (2 - p))
    b = y * torch.pow(mu, 1 - p) / (1 - p)
    c = torch.pow(mu, 2 - p) / (2 - p)
    d = 2 * (a - b + c)
    if reduction == "none":
        return d.mean(dim=1)
    return d.mean()

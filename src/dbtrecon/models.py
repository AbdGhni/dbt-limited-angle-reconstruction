"""Post-reconstruction U-Net with heteroscedastic output and MC dropout.

Input : [SIRT reconstruction (normalised), paddle support mask]
Output: corrected image (residual on top of SIRT) and a per-pixel log-variance.
"""
import torch
import torch.nn as nn

from .phantoms import MU_GLAND

SCALE = 1.0 / MU_GLAND  # glandular tissue -> 1.0 in network units


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
    )


class UncertaintyUNet(nn.Module):
    def __init__(self, base=32, p_drop=0.1):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3 = block(2, b), block(b, 2 * b), block(2 * b, 4 * b)
        self.bott = block(4 * b, 4 * b)
        self.d3 = block(8 * b, 2 * b)
        self.d2 = block(4 * b, b)
        self.d1 = block(2 * b, b)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.drop = nn.Dropout2d(p_drop)
        self.head = nn.Conv2d(b, 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, sirt_n, slab):
        x = torch.cat([sirt_n, slab], 1)
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        bt = self.drop(self.bott(self.pool(e3)))
        d3 = self.drop(self.d3(torch.cat([self.up(bt), e3], 1)))
        d2 = self.drop(self.d2(torch.cat([self.up(d3), e2], 1)))
        d1 = self.d1(torch.cat([self.up(d2), e1], 1))
        out = self.head(d1)
        mean = (sirt_n + out[:, :1]).clamp(min=0.0) * slab
        logvar = out[:, 1:2].clamp(-12.0, 4.0)
        return mean, logvar


def beta_nll(mean, logvar, target, weight, beta=0.5):
    """beta-NLL (Seitzer et al., 2022): Gaussian NLL re-weighted by var^beta,
    which keeps the mean fit as good as with MSE while learning a variance."""
    var = logvar.exp()
    nll = 0.5 * (logvar + (target - mean) ** 2 / var)
    if beta > 0:
        nll = nll * var.detach() ** beta
    return (nll * weight).sum() / weight.sum()

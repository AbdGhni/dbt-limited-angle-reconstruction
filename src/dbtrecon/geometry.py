"""Limited-angle X-ray forward model and iterative reconstruction (SIRT).

2D parallel-beam approximation of a DBT sweep in the x-z plane. Angles are
measured from the vertical (z) axis: the tube moves over a short arc above the
compressed breast and the detector sits underneath. The system matrix is built
once as a sparse matrix (pixel-driven projector with linear interpolation), so
forward projection, back-projection and SIRT run batched on CPU or GPU.
"""
import math

import numpy as np
import torch


class LimitedAngleGeometry:
    def __init__(self, n=128, pixel_mm=0.5, n_proj=9, arc_deg=25.0, device="cpu"):
        self.n = n
        self.pixel_mm = pixel_mm
        self.n_proj = n_proj
        self.arc_deg = arc_deg
        self.device = torch.device(device)
        self.angles = np.deg2rad(np.linspace(-arc_deg / 2, arc_deg / 2, n_proj))

        half = n * pixel_mm / 2.0
        smax = half * (1.0 + math.sin(np.abs(self.angles).max()))
        self.n_det = int(math.ceil(2 * smax / pixel_mm)) + 2
        det_origin = -self.n_det * pixel_mm / 2.0

        coords = (np.arange(n) + 0.5) * pixel_mm - half
        zz, xx = np.meshgrid(coords, coords, indexing="ij")  # rows = z, cols = x
        x, z = xx.ravel(), zz.ravel()
        pix = np.arange(n * n)

        rows, cols, vals = [], [], []
        for a, th in enumerate(self.angles):
            s = x * np.cos(th) - z * np.sin(th)          # detector coordinate
            u = (s - det_origin) / pixel_mm - 0.5        # continuous bin index
            i0 = np.floor(u).astype(np.int64)
            w1 = u - i0
            for idx, w in ((i0, 1.0 - w1), (i0 + 1, w1)):
                ok = (idx >= 0) & (idx < self.n_det) & (w > 0)
                rows.append(a * self.n_det + idx[ok])
                cols.append(pix[ok])
                # pixel area / bin width = pixel_mm  ->  line integrals in mm * mm^-1
                vals.append(w[ok] * pixel_mm)
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals).astype(np.float32)
        m = self.n_proj * self.n_det

        A = torch.sparse_coo_tensor(np.vstack([rows, cols]), vals, (m, n * n)).coalesce()
        self.A = A.to_sparse_csr().to(self.device)
        self.At = A.t().coalesce().to_sparse_csr().to(self.device)

        row_sum = np.bincount(rows, weights=vals, minlength=m)
        col_sum = np.bincount(cols, weights=vals, minlength=n * n)
        self.R = torch.tensor(np.where(row_sum > 0, 1.0 / np.maximum(row_sum, 1e-12), 0.0),
                              dtype=torch.float32, device=self.device)
        self.C = torch.tensor(np.where(col_sum > 0, 1.0 / np.maximum(col_sum, 1e-12), 0.0),
                              dtype=torch.float32, device=self.device)

    # ---- operators -------------------------------------------------------
    def forward(self, img):
        """img (B,1,n,n) -> sinogram (B, n_proj, n_det)."""
        b = img.shape[0]
        flat = img.reshape(b, -1).t()
        return torch.sparse.mm(self.A, flat).t().reshape(b, self.n_proj, self.n_det)

    def backward(self, sino):
        """sinogram (B, n_proj, n_det) -> image (B,1,n,n)."""
        b = sino.shape[0]
        flat = sino.reshape(b, -1).t()
        return torch.sparse.mm(self.At, flat).t().reshape(b, 1, self.n, self.n)

    # ---- acquisition -----------------------------------------------------
    def measure(self, img, I0=None, generator=None):
        """Noiseless line integrals, or Poisson noise with I0 photons per bin.

        I0 can be a scalar or a (B,) tensor (one dose level per image).
        """
        p = self.forward(img)
        if I0 is None:
            return p
        I0 = torch.as_tensor(I0, dtype=p.dtype, device=p.device)
        if I0.ndim == 1:
            I0 = I0[:, None, None]
        counts = torch.poisson(I0 * torch.exp(-p), generator=generator)
        return -torch.log(counts.clamp(min=1.0) / I0)

    # ---- reconstruction --------------------------------------------------
    def sirt(self, sino, n_iter=30, x0=None, relax=1.0, nonneg=True, support=None):
        """Simultaneous Iterative Reconstruction Technique.

        support: optional (B,1,n,n) {0,1} mask (e.g. the region between the
        compression paddles); the estimate is forced to zero outside it.
        """
        b = sino.shape[0]
        x = torch.zeros(b, 1, self.n, self.n, device=sino.device) if x0 is None else x0.clone()
        R = self.R.reshape(1, self.n_proj, self.n_det)
        C = self.C.reshape(1, 1, self.n, self.n)
        for _ in range(n_iter):
            resid = (sino - self.forward(x)) * R
            x = x + relax * C * self.backward(resid)
            if nonneg:
                x = x.clamp(min=0.0)
            if support is not None:
                x = x * support
        return x

    def data_residual(self, img, sino):
        """Relative data mismatch ||A x - y|| / ||y|| per image."""
        r = self.forward(img) - sino
        return (r.flatten(1).norm(dim=1) / sino.flatten(1).norm(dim=1)).cpu().numpy()

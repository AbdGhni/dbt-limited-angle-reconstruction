"""Evaluation: image quality, data consistency, artefact spread function,
calcification preservation, uncertainty quality and out-of-distribution behaviour."""
import numpy as np
import torch
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity

from .models import SCALE
from .phantoms import MU_GLAND

_trapz = getattr(np, "trapezoid", None) or np.trapz


@torch.no_grad()
def mc_predict(model, data, geom, device="cpu", mc=10, dc_iters=5, batch=32):
    """MC-dropout prediction + data-consistency refinement.

    Returns images in mm^-1: cnn (mean of MC passes), cnn_dc (cnn followed by a
    few SIRT iterations on the measured projections), and per-pixel std maps:
    aleatoric (predicted variance), epistemic (spread of MC passes), total.
    """
    model.to(device)
    out = {k: [] for k in ("cnn", "cnn_dc", "std_alea", "std_epi", "std_total")}
    for i in range(0, len(data["gt"]), batch):
        sl = slice(i, i + batch)
        sirt = data["sirt"][sl].to(device) * SCALE
        slab = data["slab"][sl].to(device)
        sino = data["sino"][sl].to(device)
        model.train() if mc > 1 else model.eval()   # train() only enables dropout (GroupNorm has no running stats)
        means, vars_ = [], []
        for _ in range(max(mc, 1)):
            m, lv = model(sirt, slab)
            means.append(m)
            vars_.append(lv.exp())
        means, vars_ = torch.stack(means), torch.stack(vars_)
        mean = means.mean(0)
        alea = vars_.mean(0)
        epi = means.var(0, unbiased=False)
        cnn = mean / SCALE
        cnn_dc = geom.sirt(sino, n_iter=dc_iters, x0=cnn, support=slab) if dc_iters > 0 else cnn
        out["cnn"].append(cnn.cpu())
        out["cnn_dc"].append(cnn_dc.cpu())
        # outside the paddles the image is known to be air: no uncertainty there
        out["std_alea"].append((alea.sqrt() / SCALE * slab).cpu())
        out["std_epi"].append((epi.sqrt() / SCALE * slab).cpu())
        out["std_total"].append(((alea + epi).sqrt() / SCALE * slab).cpu())
    model.eval()
    return {k: torch.cat(v) for k, v in out.items()}


def image_metrics(rec, gt, slab):
    """PSNR (peak = glandular attenuation), RMSE and SSIM inside the paddle region."""
    rec, gt, slab = rec[:, 0].numpy(), gt[:, 0].numpy(), slab[:, 0].numpy().astype(bool)
    psnr, rmse, ssim = [], [], []
    for r, g, s in zip(rec, gt, slab):
        mse = ((r - g) ** 2)[s].mean()
        psnr.append(10 * np.log10(MU_GLAND ** 2 / mse))
        rmse.append(np.sqrt(mse))
        rows = np.where(s.any(1))[0]
        ssim.append(structural_similarity(r[rows[0]:rows[-1] + 1], g[rows[0]:rows[-1] + 1],
                                          data_range=MU_GLAND))
    return {"psnr_db": float(np.mean(psnr)), "rmse_mm-1": float(np.mean(rmse)),
            "ssim": float(np.mean(ssim)), "psnr_per_image": np.array(psnr)}


def calc_contrast_ratio(rec, gt, calcs, half=3):
    """Reconstructed / true local contrast of each calcification (1 = preserved)."""
    ratios = []
    rec, gt = rec[:, 0].numpy(), gt[:, 0].numpy()
    for k, pts in enumerate(calcs):
        for z, x in pts:
            z0, z1 = max(z - half, 0), z + half + 1
            x0, x1 = max(x - half, 0), x + half + 1
            g_bg = np.median(gt[k, z0:z1, x0:x1])
            r_bg = np.median(rec[k, z0:z1, x0:x1])
            true_c = gt[k, z, x] - g_bg
            if true_c > 0.1:
                ratios.append((rec[k, z, x] - r_bg) / true_c)
    return float(np.median(ratios)) if ratios else float("nan")


def artefact_spread_fwhm(rec, points, pixel_mm):
    """FWHM along z (depth) of the reconstructed calcification (artefact spread function)."""
    fw = []
    rec = rec[:, 0].numpy()
    for k, (z, x) in enumerate(points):
        col = rec[k, :, x] - np.median(rec[k, :, max(x - 8, 0):x - 3])  # remove adipose background
        prof = col / max(col[z], 1e-6)
        lo = z
        while lo > 0 and prof[lo - 1] >= 0.5:
            lo -= 1
        hi = z
        while hi < len(prof) - 1 and prof[hi + 1] >= 0.5:
            hi += 1
        fw.append((hi - lo + 1) * pixel_mm)
    return float(np.mean(fw)), np.array(fw)


def uncertainty_quality(rec, std, gt, mask, n_sample=200_000, seed=0):
    """Spearman(std, |error|), AUSE of the sparsification curve, 95% coverage."""
    m = mask.numpy().astype(bool)
    err = (rec[:, 0].numpy() - gt[:, 0].numpy())[m]
    s = std[:, 0].numpy()[m]
    rng = np.random.default_rng(seed)
    if len(err) > n_sample:
        sel = rng.choice(len(err), n_sample, replace=False)
        err, s = err[sel], s[sel]
    ae = np.abs(err)
    rho = spearmanr(s, ae).correlation
    fracs = np.linspace(0, 0.95, 20)

    def curve(order):
        sq = (err ** 2)[order]
        n = len(sq)
        return np.array([np.sqrt(sq[int(f * n):].mean()) for f in fracs])

    by_unc = curve(np.argsort(-s))
    by_err = curve(np.argsort(-ae))
    ause = float(_trapz(by_unc - by_err, fracs) / (by_err[0] * fracs[-1]))  # normalised by full-image RMSE
    coverage = float(np.mean(ae <= 1.96 * s))
    return {"spearman_std_vs_abs_err": float(rho), "ause_normalised": ause,
            "coverage_95": coverage, "fracs": fracs, "sparse_unc": by_unc, "sparse_oracle": by_err}

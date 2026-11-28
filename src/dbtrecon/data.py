"""Dataset simulation: phantom -> noisy limited-angle projections -> SIRT."""
import numpy as np
import torch

from .phantoms import PhantomConfig, make_phantom, point_phantom


def _simulate(geom, imgs, slabs, I0, sirt_iters, batch, device):
    gt = torch.tensor(np.stack(imgs))[:, None]
    slab = torch.tensor(np.stack(slabs).astype(np.float32))[:, None]
    I0 = torch.as_tensor(I0, dtype=torch.float32)
    sirt_out, sinos = [], []
    for i in range(0, len(gt), batch):
        g = gt[i:i + batch].to(device)
        s = slab[i:i + batch].to(device)
        y = geom.measure(g, I0=I0[i:i + batch].to(device))
        x = geom.sirt(y, n_iter=sirt_iters, support=s)
        sirt_out.append(x.cpu())
        sinos.append(y.cpu())
    return gt, slab, torch.cat(sirt_out), torch.cat(sinos)


def build_split(geom, n_items, seed, phantom_cfg=None, I0_range=(1000.0, 5000.0),
                sirt_iters=30, batch=64, device="cpu"):
    """Simulate n_items phantoms. Returns a dict of CPU tensors + light metadata."""
    phantom_cfg = phantom_cfg or PhantomConfig(n=geom.n, pixel_mm=geom.pixel_mm)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    imgs, slabs, masks, clips, calcs = [], [], [], [], []
    for _ in range(n_items):
        img, meta = make_phantom(phantom_cfg, rng)
        imgs.append(img)
        slabs.append(meta["slab"])
        masks.append(meta["mask"])
        clips.append(meta["clip_mask"] if meta["clip_mask"] is not None
                     else np.zeros_like(meta["mask"]))
        calcs.append(meta["calcs"])
    I0 = rng.uniform(*I0_range, size=n_items)
    gt, slab, sirt, sino = _simulate(geom, imgs, slabs, I0, sirt_iters, batch, device)
    return {"gt": gt, "slab": slab, "sirt": sirt, "sino": sino,
            "mask": torch.tensor(np.stack(masks)),
            "clip": torch.tensor(np.stack(clips)),
            "calcs": calcs, "I0": torch.tensor(I0, dtype=torch.float32)}


def build_point_split(geom, n_items, seed, I0=5000.0, sirt_iters=30, device="cpu"):
    """Single-calcification phantoms used to measure the artefact spread function."""
    cfg = PhantomConfig(n=geom.n, pixel_mm=geom.pixel_mm)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    imgs, slabs, masks, points = [], [], [], []
    for _ in range(n_items):
        img, meta = point_phantom(cfg, rng)
        imgs.append(img)
        slabs.append(meta["slab"])
        masks.append(meta["mask"])
        points.append(meta["point"])
    gt, slab, sirt, sino = _simulate(geom, imgs, slabs, np.full(n_items, I0),
                                     sirt_iters, 64, device)
    return {"gt": gt, "slab": slab, "sirt": sirt, "sino": sino,
            "mask": torch.tensor(np.stack(masks)), "points": points}

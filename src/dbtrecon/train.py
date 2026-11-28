"""Training loop: MSE warm-up, then beta-NLL to learn the aleatoric variance."""
import copy
import time

import numpy as np
import torch

from .models import SCALE, beta_nll


def _batch(data, idx, device, flip=False):
    sirt = data["sirt"][idx].to(device) * SCALE
    gt = data["gt"][idx].to(device) * SCALE
    slab = data["slab"][idx].to(device)
    if flip:  # z-flip: valid because the angular sweep is symmetric
        sirt, gt, slab = sirt.flip(2), gt.flip(2), slab.flip(2)
    return sirt, gt, slab


@torch.no_grad()
def val_psnr(model, data, device, batch=64):
    model.eval()
    psnrs = []
    for i in range(0, len(data["gt"]), batch):
        idx = torch.arange(i, min(i + batch, len(data["gt"])))
        sirt, gt, slab = _batch(data, idx, device)
        mean, _ = model(sirt, slab)
        mse = (((mean - gt) ** 2) * slab).flatten(1).sum(1) / slab.flatten(1).sum(1)
        psnrs.append((10 * torch.log10(1.0 / mse)).cpu())
    return torch.cat(psnrs).mean().item()


def train(model, train_data, val_data, epochs=20, batch=16, lr=2e-3, warmup_frac=0.25,
          device="cpu", log=print):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    n = len(train_data["gt"])
    steps = epochs * ((n + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    warm = int(round(epochs * warmup_frac))
    history = {"epoch": [], "loss": [], "val_psnr": [], "phase": []}
    best, best_state = -np.inf, None
    for ep in range(epochs):
        model.train()
        t0, losses = time.time(), []
        perm = torch.randperm(n)
        phase = "mse" if ep < warm else "beta-nll"
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            sirt, gt, slab = _batch(train_data, idx, device, flip=bool(torch.rand(1) < 0.5))
            mean, logvar = model(sirt, slab)
            if phase == "mse":
                loss = (((mean - gt) ** 2) * slab).sum() / slab.sum()
            else:
                loss = beta_nll(mean, logvar, gt, slab)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
        vp = val_psnr(model, val_data, device)
        history["epoch"].append(ep + 1)
        history["loss"].append(float(np.mean(losses)))
        history["val_psnr"].append(vp)
        history["phase"].append(phase)
        # keep the best model of the NLL phase (the variance head is untrained before)
        if phase == "beta-nll" and vp > best:
            best, best_state = vp, copy.deepcopy(model.state_dict())
        log(f"epoch {ep + 1:3d}/{epochs} [{phase:8s}] loss {np.mean(losses):.4f} "
            f"val PSNR {vp:.2f} dB ({time.time() - t0:.0f}s)")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history

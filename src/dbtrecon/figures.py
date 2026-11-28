"""Figures for the README / notebook."""
import numpy as np
import matplotlib.pyplot as plt

from .phantoms import MU_GLAND

VMAX = 0.1  # display window in mm^-1 (adipose ~0.046, gland ~0.080)


def _im(ax, img, title, vmax=VMAX, cmap="gray", vmin=0.0):
    ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_setup(data, geom, path, k=4):
    fig, axes = plt.subplots(2, k, figsize=(3 * k, 6.2))
    for i in range(k):
        _im(axes[0, i], data["gt"][i, 0], f"phantom {i + 1}")
        _im(axes[1, i], data["sirt"][i, 0], f"SIRT, {geom.n_proj} proj / {geom.arc_deg:.0f}°")
    axes[0, 0].set_ylabel("z (depth)")
    axes[1, 0].set_ylabel("z (depth)")
    fig.suptitle("Synthetic x-z slices (top) and limited-angle SIRT reconstructions (bottom)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_reconstructions(data, pred, idx, path):
    cols = ["ground truth", "SIRT", "CNN", "CNN + data consistency", "|error| CNN", "predicted std"]
    fig, axes = plt.subplots(len(idx), 6, figsize=(17, 2.9 * len(idx)))
    axes = np.atleast_2d(axes)
    for r, i in enumerate(idx):
        gt = data["gt"][i, 0]
        _im(axes[r, 0], gt, cols[0])
        _im(axes[r, 1], data["sirt"][i, 0], cols[1])
        _im(axes[r, 2], pred["cnn"][i, 0], cols[2])
        _im(axes[r, 3], pred["cnn_dc"][i, 0], cols[3])
        err = (pred["cnn"][i, 0] - gt).abs()
        _im(axes[r, 4], err, cols[4], vmax=0.03, cmap="magma")
        _im(axes[r, 5], pred["std_total"][i, 0], cols[5], vmax=0.03, cmap="magma")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_asf(point_data, preds, pixel_mm, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, rec in preds.items():
        profs = []
        for k, (z, x) in enumerate(point_data["points"]):
            col = rec[k, 0, :, x].numpy() - np.median(rec[k, 0, :, max(x - 8, 0):x - 3].numpy())
            col = col / max(col[z], 1e-6)
            lo, hi = z - 30, z + 31
            if lo >= 0 and hi <= len(col):
                profs.append(col[lo:hi])
        prof = np.mean(profs, 0)
        ax.plot((np.arange(len(prof)) - 30) * pixel_mm, prof, label=name)
    ax.axhline(0.5, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("distance along z (depth) from the calcification [mm]")
    ax.set_ylabel("normalised signal")
    ax.set_title("Artefact spread function (depth blur of a point)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_uncertainty(unc, rec, std, gt, mask, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(unc["fracs"], unc["sparse_unc"] / MU_GLAND, label="remove most uncertain pixels first")
    ax.plot(unc["fracs"], unc["sparse_oracle"] / MU_GLAND, "--", label="oracle (remove largest errors first)")
    ax.set_xlabel("fraction of pixels removed")
    ax.set_ylabel("RMSE of remaining pixels (x gland)")
    ax.set_title(f"Sparsification (AUSE = {unc['ause_normalised']:.3f})")
    ax.legend(fontsize=8)
    m = mask.numpy().astype(bool)
    ae = np.abs(rec[:, 0].numpy() - gt[:, 0].numpy())[m]
    s = std[:, 0].numpy()[m]
    qs = np.quantile(s, np.linspace(0, 1, 11))
    xs, ys = [], []
    for a, b in zip(qs[:-1], qs[1:]):
        sel = (s >= a) & (s <= b)
        xs.append(s[sel].mean())
        ys.append(np.sqrt((ae[sel] ** 2).mean()))
    ax = axes[1]
    ax.plot(xs, ys, "o-", label="model")
    lim = max(max(xs), max(ys)) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=0.8, label="perfect calibration")
    ax.set_xlabel("predicted std [mm$^{-1}$] (decile bins)")
    ax.set_ylabel("observed RMSE [mm$^{-1}$]")
    ax.set_title(f"Calibration (Spearman std vs |err| = {unc['spearman_std_vs_abs_err']:.2f})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_ood(sets, path):
    """sets: list of (label, data, pred, index)."""
    fig, axes = plt.subplots(len(sets), 5, figsize=(14.5, 2.9 * len(sets)))
    axes = np.atleast_2d(axes)
    for r, (label, data, pred, i) in enumerate(sets):
        _im(axes[r, 0], data["gt"][i, 0], f"{label}: ground truth")
        _im(axes[r, 1], data["sirt"][i, 0], "SIRT")
        _im(axes[r, 2], pred["cnn"][i, 0], "CNN")
        _im(axes[r, 3], (pred["cnn"][i, 0] - data["gt"][i, 0]).abs(), "|error| CNN", vmax=0.03, cmap="magma")
        _im(axes[r, 4], pred["std_total"][i, 0], "predicted std", vmax=0.03, cmap="magma")
        if data["clip"][i].any():
            for c in (0, 4):
                axes[r, c].contour(data["clip"][i].numpy(), levels=[0.5], colors="cyan", linewidths=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_training(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(history["epoch"], history["loss"])
    ax[0].set_title("training loss (MSE warm-up, then beta-NLL)")
    ax[0].set_xlabel("epoch")
    ax[1].plot(history["epoch"], history["val_psnr"])
    ax[1].set_title("validation PSNR [dB]")
    ax[1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)

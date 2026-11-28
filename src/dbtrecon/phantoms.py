"""Synthetic breast-texture phantoms in the x-z plane of a compressed breast.

The x-z plane (orthogonal to the detector, containing the X-ray tube sweep) is
where limited-angle artefacts are strongest in digital breast tomosynthesis
(DBT). Each phantom is a 2D attenuation map in mm^-1 (approx. 20 keV values).

Texture model: power-law (1/f^beta) noise thresholded into adipose/glandular
tissue, the standard way to mimic mammographic parenchyma (beta close to 3).
"""
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

# Linear attenuation coefficients at ~20 keV (mm^-1)
MU_AIR = 0.0
MU_ADIPOSE = 0.0456
MU_GLAND = 0.0802
MU_SKIN = 0.0802
MU_MASS = 0.0840
MU_CLIP = 1.2      # metallic marker: far brighter than anything in training


@dataclass
class PhantomConfig:
    n: int = 128                     # image size (pixels), square grid
    pixel_mm: float = 0.5            # pixel size in mm
    thickness_mm: tuple = (35.0, 55.0)   # compressed breast thickness
    gland_frac: tuple = (0.15, 0.45)     # fraction of glandular tissue
    beta: tuple = (2.7, 3.3)             # power-law exponent of the texture
    p_mass: float = 0.5                  # probability of a mass
    calc_clusters: tuple = (0, 2)        # min/max number of calcification clusters
    calc_contrast: tuple = (0.25, 0.6)   # extra attenuation of a calcification pixel
    clip: bool = False                   # add a metallic biopsy clip (out-of-distribution)
    extra: dict = field(default_factory=dict)


def power_law_noise(n, beta, rng):
    """Gaussian random field with power spectrum ~ 1/f^beta."""
    fx = np.fft.fftfreq(n)
    f = np.sqrt(fx[None, :] ** 2 + fx[:, None] ** 2)
    f[0, 0] = 1.0
    amp = f ** (-beta / 2.0)
    amp[0, 0] = 0.0
    white = np.fft.fft2(rng.standard_normal((n, n)))
    field_ = np.real(np.fft.ifft2(white * amp))
    return (field_ - field_.mean()) / (field_.std() + 1e-8)


def breast_mask(n, pixel_mm, thickness_mm, rng):
    """Compressed breast in x-z: flat between paddles, rounded at the nipple side."""
    t_px = thickness_mm / pixel_mm
    zc = n / 2.0
    z = np.arange(n)[:, None] + 0.5
    x = np.arange(n)[None, :] + 0.5
    r = t_px / 2.0
    x_end = rng.uniform(0.78, 0.95) * n
    inside_z = np.abs(z - zc) <= r
    dz = np.clip(r ** 2 - (z - zc) ** 2, 0, None)
    inside_x = x <= (x_end - r + np.sqrt(dz))
    return inside_z & inside_x


def slab_mask(n, pixel_mm, thickness_mm):
    """Region between the compression paddles. The compressed thickness is known
    on a real DBT system, so it is a legitimate prior for every method."""
    t_px = thickness_mm / pixel_mm
    z = np.arange(n)[:, None] + 0.5
    m = np.abs(z - n / 2.0) <= t_px / 2.0 + 1.0
    return np.repeat(m, n, axis=1)


def _add_mass(img, mask, rng, pixel_mm):
    n = img.shape[0]
    core = ndimage.binary_erosion(mask, iterations=int(8 / pixel_mm))
    pts = np.argwhere(core)
    if len(pts) == 0:
        return img, None
    cz, cx = pts[rng.integers(len(pts))]
    a = rng.uniform(3, 8) / pixel_mm
    b = a * rng.uniform(0.6, 1.0)
    ang = rng.uniform(0, np.pi)
    z, x = np.mgrid[0:n, 0:n] + 0.5
    dz, dx = z - cz, x - cx
    u = dx * np.cos(ang) + dz * np.sin(ang)
    v = -dx * np.sin(ang) + dz * np.cos(ang)
    phi = np.arctan2(v, u)
    spic = np.ones_like(phi)
    for _ in range(2):  # irregular, mildly lobulated margin
        k = rng.integers(3, 9)
        spic += rng.uniform(0.0, 0.08) * np.sin(k * phi + rng.uniform(0, 2 * np.pi))
    rr = np.sqrt((u / a) ** 2 + (v / b) ** 2) / spic
    w = 1.0 / (1.0 + np.exp((rr - 1.0) * 10.0))
    img = img * (1 - w) + MU_MASS * w
    return img, (int(cz), int(cx))


def _add_calcs(img, mask, rng, pixel_mm, contrast):
    n = img.shape[0]
    core = ndimage.binary_erosion(mask, iterations=int(5 / pixel_mm))
    pts = np.argwhere(core)
    calcs = []
    if len(pts) == 0:
        return img, calcs
    cz, cx = pts[rng.integers(len(pts))]
    for _ in range(rng.integers(3, 10)):
        z = int(np.clip(cz + rng.normal(0, 2.0 / pixel_mm), 0, n - 1))
        x = int(np.clip(cx + rng.normal(0, 2.0 / pixel_mm), 0, n - 1))
        if not mask[z, x]:
            continue
        img[z, x] += rng.uniform(*contrast)
        if rng.random() < 0.3:  # some elongated (2-pixel) calcifications
            z2 = min(z + 1, n - 1) if rng.random() < 0.5 else z
            x2 = min(x + 1, n - 1) if z2 == z else x
            img[z2, x2] += rng.uniform(*contrast) * 0.7
        calcs.append((z, x))
    return img, calcs


def _add_clip(img, mask, rng, pixel_mm):
    """Metallic biopsy marker: thin, very attenuating segment never seen in training."""
    core = ndimage.binary_erosion(mask, iterations=int(6 / pixel_mm))
    pts = np.argwhere(core)
    clip_mask = np.zeros_like(mask)
    if len(pts) == 0:
        return img, clip_mask
    cz, cx = pts[rng.integers(len(pts))]
    length = rng.uniform(4, 6) / pixel_mm
    ang = rng.uniform(0, np.pi)
    for t in np.linspace(-length / 2, length / 2, int(length * 2)):
        z = int(round(cz + t * np.sin(ang)))
        x = int(round(cx + t * np.cos(ang)))
        if 0 <= z < img.shape[0] and 0 <= x < img.shape[1]:
            clip_mask[z, x] = True
    img = np.where(clip_mask, MU_CLIP, img)
    return img, clip_mask


def make_phantom(cfg: PhantomConfig, rng: np.random.Generator):
    """Return (attenuation map in mm^-1 as float32, metadata dict)."""
    n, ps = cfg.n, cfg.pixel_mm
    thickness = rng.uniform(*cfg.thickness_mm)
    mask = breast_mask(n, ps, thickness, rng)

    beta = rng.uniform(*cfg.beta)
    g = rng.uniform(*cfg.gland_frac)
    tex = power_law_noise(n, beta, rng)
    thr = np.quantile(tex[mask], 1 - g)
    # soft threshold keeps partial-volume transitions between tissues
    gland = 1.0 / (1.0 + np.exp(-(tex - thr) * 6.0))

    img = np.where(mask, MU_ADIPOSE + (MU_GLAND - MU_ADIPOSE) * gland, MU_AIR)
    skin = mask & ~ndimage.binary_erosion(mask, iterations=3)
    img = np.where(skin, MU_SKIN, img)

    meta = {"thickness_mm": thickness, "gland_frac": g, "beta": beta,
            "mask": mask, "slab": slab_mask(n, ps, thickness),
            "mass": None, "calcs": [], "clip_mask": None}
    if rng.random() < cfg.p_mass:
        img, meta["mass"] = _add_mass(img, mask, rng, ps)
    for _ in range(rng.integers(cfg.calc_clusters[0], cfg.calc_clusters[1] + 1)):
        img, c = _add_calcs(img, mask, rng, ps, cfg.calc_contrast)
        meta["calcs"] += c
    if cfg.clip:
        img, meta["clip_mask"] = _add_clip(img, mask, rng, ps)
    img = np.where(mask, img, MU_AIR)
    return img.astype(np.float32), meta


def point_phantom(cfg: PhantomConfig, rng, contrast=0.4):
    """Uniform adipose slab + one calcification, for the artefact spread function."""
    n, ps = cfg.n, cfg.pixel_mm
    mask = breast_mask(n, ps, 45.0, rng)
    img = np.where(mask, MU_ADIPOSE, MU_AIR).astype(np.float32)
    core = ndimage.binary_erosion(mask, iterations=int(10 / ps))
    pts = np.argwhere(core)
    z, x = pts[rng.integers(len(pts))]
    img[z, x] += contrast
    return img, {"mask": mask, "slab": slab_mask(n, ps, 45.0), "point": (int(z), int(x))}

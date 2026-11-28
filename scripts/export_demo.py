"""Export precomputed cases for the static web demo (docs/data.json).

    PYTHONPATH=src python scripts/export_demo.py --weights results/model_quick.pt --base 24

Every map is quantised to uint8 and base64-encoded; the page decodes and draws
them on canvas, so the demo runs anywhere (GitHub Pages) without a server.
"""
import argparse
import base64
import json
import warnings

import numpy as np
from scipy import ndimage
import torch

from dbtrecon.data import build_split
from dbtrecon.evaluate import mc_predict
from dbtrecon.geometry import LimitedAngleGeometry
from dbtrecon.models import UncertaintyUNet
from dbtrecon.phantoms import MU_GLAND, PhantomConfig
from dbtrecon.run import GEOMETRY

warnings.filterwarnings("ignore", message=".*[Ss]parse.*")

IMG_MAX = 0.12   # mm^-1 mapped to 255 for attenuation maps
ERR_MAX = 0.04   # mm^-1 mapped to 255 for error / std maps


def enc(a, vmax):
    q = np.clip(np.asarray(a) / vmax * 255.0, 0, 255).round().astype(np.uint8)
    return base64.b64encode(q.tobytes()).decode()


def main(weights, base, out, per_set=4):
    geom = LimitedAngleGeometry(**GEOMETRY)
    n, ps = geom.n, geom.pixel_mm
    model = UncertaintyUNet(base=base)
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    sets = [
        ("standard", "Typical breast", "Normal density and dose, as in training.",
         dict(seed=101, phantom_cfg=PhantomConfig(n=n, pixel_mm=ps))),
        ("dense", "Dense breast", "60-80 % glandular tissue: denser than anything seen in training.",
         dict(seed=102, phantom_cfg=PhantomConfig(n=n, pixel_mm=ps, gland_frac=(0.6, 0.8), calc_clusters=(1, 2)))),
        ("low_dose", "Low dose", "4-10x fewer photons: noisier projections than in training.",
         dict(seed=103, I0_range=(250.0, 500.0), phantom_cfg=PhantomConfig(n=n, pixel_mm=ps, calc_clusters=(1, 2)))),
        ("clip", "Metallic biopsy clip", "A metal marker never seen in training (outlined in cyan).",
         dict(seed=104, phantom_cfg=PhantomConfig(n=n, pixel_mm=ps, clip=True, calc_clusters=(1, 2)))),
    ]
    cases = []
    for key, title, desc, kw in sets:
        d = build_split(geom, per_set, **kw)
        p = mc_predict(model, d, geom, mc=16, dc_iters=5)
        for i in range(per_set):
            gt = d["gt"][i, 0].numpy()
            slab = d["slab"][i, 0].numpy().astype(bool)
            clip = d["clip"][i].numpy().astype(bool)
            if clip.any():  # score the image outside the clip and a 3-pixel margin
                slab = slab & ~ndimage.binary_dilation(clip, iterations=3)

            def psnr(rec):
                mse = ((rec - gt) ** 2)[slab].mean()
                return float(10 * np.log10(MU_GLAND ** 2 / mse))

            cnn = p["cnn"][i, 0].numpy()
            cases.append({
                "set": key, "title": f"{title} #{i + 1}", "desc": desc,
                "psnr": {"sirt": round(psnr(d["sirt"][i, 0].numpy()), 2),
                         "cnn": round(psnr(cnn), 2),
                         "cnn_dc": round(psnr(p["cnn_dc"][i, 0].numpy()), 2)},
                "maps": {
                    "gt": enc(gt, IMG_MAX),
                    "sirt": enc(d["sirt"][i, 0].numpy(), IMG_MAX),
                    "cnn": enc(cnn, IMG_MAX),
                    "cnn_dc": enc(p["cnn_dc"][i, 0].numpy(), IMG_MAX),
                    "err": enc(np.abs(cnn - gt), ERR_MAX),
                    "std": enc(p["std_total"][i, 0].numpy(), ERR_MAX),
                },
                "clip": enc(d["clip"][i].numpy().astype(np.float32), 1.0) if d["clip"][i].any() else None,
            })
    meta = {"n": n, "pixel_mm": ps, "img_max": IMG_MAX, "err_max": ERR_MAX,
            "n_proj": geom.n_proj, "arc_deg": geom.arc_deg, "mu_gland": MU_GLAND}
    with open(out, "w") as f:
        json.dump({"meta": meta, "cases": cases}, f, separators=(",", ":"))
    print(f"{len(cases)} cases -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="results/model_quick.pt")
    ap.add_argument("--base", type=int, default=24)
    ap.add_argument("--out", default="docs/data.json")
    a = ap.parse_args()
    main(a.weights, a.base, a.out)

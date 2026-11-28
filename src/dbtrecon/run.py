"""End-to-end pipeline: simulate -> train -> evaluate -> figures + metrics.json.

    python -m dbtrecon.run --config quick   # CPU, ~15 min
    python -m dbtrecon.run --config colab   # GPU (Colab T4), ~1 h
"""
import argparse
import json
import os
import time
import warnings

import numpy as np
import torch

from . import figures
from .data import build_point_split, build_split
from .evaluate import (artefact_spread_fwhm, calc_contrast_ratio, image_metrics,
                       mc_predict, uncertainty_quality)
from .geometry import LimitedAngleGeometry
from .models import UncertaintyUNet
from .phantoms import PhantomConfig
from .train import train

warnings.filterwarnings("ignore", message=".*[Ss]parse.*")

GEOMETRY = dict(n=128, pixel_mm=0.5, n_proj=9, arc_deg=25.0)

CONFIGS = {
    "quick": dict(n_train=1000, n_val=100, n_test=100, n_ood=40, n_points=30, epochs=14,
                  batch=16, base=24, lr=2e-3, mc=8, sirt_iters=30, dc_iters=5),
    "colab": dict(n_train=8000, n_val=300, n_test=300, n_ood=150, n_points=60, epochs=60,
                  batch=32, base=48, lr=1e-3, mc=16, sirt_iters=30, dc_iters=5),
}


def auroc(scores_pos, scores_neg):
    """Probability that a positive pixel gets a higher score than a negative one."""
    s = np.concatenate([scores_pos, scores_neg])
    ranks = s.argsort().argsort() + 1
    n1, n0 = len(scores_pos), len(scores_neg)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def simulate_all(cfg, geom, device, log=print):
    n, ps = geom.n, geom.pixel_mm
    t0 = time.time()
    d = {
        "train": build_split(geom, cfg["n_train"], seed=1, sirt_iters=cfg["sirt_iters"], device=device),
        "val": build_split(geom, cfg["n_val"], seed=2, sirt_iters=cfg["sirt_iters"], device=device),
        "test": build_split(geom, cfg["n_test"], seed=3, sirt_iters=cfg["sirt_iters"], device=device),
        # out-of-distribution sets
        "dense": build_split(geom, cfg["n_ood"], seed=4, device=device, sirt_iters=cfg["sirt_iters"],
                             phantom_cfg=PhantomConfig(n=n, pixel_mm=ps, gland_frac=(0.6, 0.8))),
        "low_dose": build_split(geom, cfg["n_ood"], seed=5, device=device, sirt_iters=cfg["sirt_iters"],
                                I0_range=(250.0, 500.0)),
        "clip": build_split(geom, cfg["n_ood"], seed=6, device=device, sirt_iters=cfg["sirt_iters"],
                            phantom_cfg=PhantomConfig(n=n, pixel_mm=ps, clip=True)),
        "points": build_point_split(geom, cfg["n_points"], seed=7, sirt_iters=cfg["sirt_iters"], device=device),
    }
    log(f"simulation done in {time.time() - t0:.0f}s")
    return d


def evaluate_all(model, d, geom, cfg, device, fig_dir, history=None, log=print):
    os.makedirs(fig_dir, exist_ok=True)
    res = {}
    preds = {}
    for name in ("test", "dense", "low_dose", "clip", "points"):
        preds[name] = mc_predict(model, d[name], geom, device, mc=cfg["mc"], dc_iters=cfg["dc_iters"])

    # 1. image quality + data consistency on the in-distribution test set
    t, p = d["test"], preds["test"]
    methods = {"SIRT": t["sirt"], "CNN": p["cnn"], "CNN+DC": p["cnn_dc"]}
    res["test"] = {}
    for m, rec in methods.items():
        im = image_metrics(rec, t["gt"], t["slab"])
        im.pop("psnr_per_image")
        im["data_residual"] = float(np.mean(geom.data_residual(rec.to(geom.device), t["sino"].to(geom.device))))
        im["calc_contrast_ratio"] = calc_contrast_ratio(rec, t["gt"], t["calcs"])
        res["test"][m] = im
    res["test"]["ground_truth_data_residual"] = float(np.mean(
        geom.data_residual(t["gt"].to(geom.device), t["sino"].to(geom.device))))

    # 2. artefact spread function (depth blur of a point)
    pt, pp = d["points"], preds["points"]
    res["asf_fwhm_z_mm"] = {m: artefact_spread_fwhm(r, pt["points"], geom.pixel_mm)[0]
                           for m, r in {"SIRT": pt["sirt"], "CNN": pp["cnn"], "CNN+DC": pp["cnn_dc"]}.items()}

    # 3. uncertainty quality (in distribution)
    unc = uncertainty_quality(p["cnn"], p["std_total"], t["gt"], t["mask"])
    res["uncertainty_test"] = {k: v for k, v in unc.items() if not isinstance(v, np.ndarray)}
    res["uncertainty_test"]["mean_std_alea"] = float(p["std_alea"][t["mask"][:, None]].mean())
    res["uncertainty_test"]["mean_std_epi"] = float(p["std_epi"][t["mask"][:, None]].mean())

    # 4. out-of-distribution behaviour
    res["ood"] = {}
    for name in ("test", "dense", "low_dose", "clip"):
        dd, pp_ = d[name], preds[name]
        mk = dd["mask"][:, None]
        res["ood"][name] = {
            "psnr_SIRT": image_metrics(dd["sirt"], dd["gt"], dd["slab"])["psnr_db"],
            "psnr_CNN": image_metrics(pp_["cnn"], dd["gt"], dd["slab"])["psnr_db"],
            "psnr_CNN+DC": image_metrics(pp_["cnn_dc"], dd["gt"], dd["slab"])["psnr_db"],
            "mean_std_total": float(pp_["std_total"][mk].mean()),
            "mean_std_epi": float(pp_["std_epi"][mk].mean()),
        }
    c, pc = d["clip"], preds["clip"]
    clip = c["clip"][:, None].bool()
    near = torch.nn.functional.max_pool2d(clip.float(), 7, 1, 3).bool()   # clip + 3 px margin
    rest = c["mask"][:, None].bool() & ~near
    err = (pc["cnn"] - c["gt"]).abs()
    excl = c["slab"] * (~near).float()
    res["ood"]["clip"].update({
        "psnr_SIRT_outside_clip": image_metrics(c["sirt"], c["gt"], excl)["psnr_db"],
        "psnr_CNN_outside_clip": image_metrics(pc["cnn"], c["gt"], excl)["psnr_db"],
        "std_on_clip_over_std_elsewhere": float(pc["std_total"][clip].mean() / pc["std_total"][rest].mean()),
        "abs_err_on_clip_CNN": float(err[clip].mean()),
        "abs_err_on_clip_CNN+DC": float((pc["cnn_dc"] - c["gt"]).abs()[clip].mean()),
        "auroc_std_flags_clip_pixels": auroc(pc["std_total"][clip].numpy(), pc["std_total"][rest].numpy()),
        "auroc_epistemic_flags_clip_pixels": auroc(pc["std_epi"][clip].numpy(), pc["std_epi"][rest].numpy()),
    })

    # figures
    figures.fig_setup(t, geom, f"{fig_dir}/01_phantoms_and_sirt.png")
    figures.fig_reconstructions(t, p, [0, 1, 2], f"{fig_dir}/02_reconstructions.png")
    figures.fig_asf(pt, {"SIRT": pt["sirt"], "CNN": pp["cnn"], "CNN+DC": pp["cnn_dc"]},
                    geom.pixel_mm, f"{fig_dir}/03_artefact_spread_function.png")
    figures.fig_uncertainty(unc, p["cnn"], p["std_total"], t["gt"], t["mask"],
                            f"{fig_dir}/04_uncertainty_calibration.png")
    figures.fig_ood([("dense breast", d["dense"], preds["dense"], 0),
                     ("low dose", d["low_dose"], preds["low_dose"], 0),
                     ("biopsy clip", c, pc, 0)], f"{fig_dir}/05_out_of_distribution.png")
    if history:
        figures.fig_training(history, f"{fig_dir}/06_training.png")
    return res, preds


def main(config="quick", out="results", device=None, eval_only=False, log=print):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CONFIGS[config]
    torch.manual_seed(0)
    np.random.seed(0)
    log(f"device={device} config={config} {cfg}")
    geom = LimitedAngleGeometry(**GEOMETRY, device=device)
    d = simulate_all(cfg, geom, device, log)
    model = UncertaintyUNet(base=cfg["base"])
    log(f"model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
    os.makedirs(out, exist_ok=True)
    if eval_only:  # reuse a trained model and its training history
        model.load_state_dict(torch.load(f"{out}/model_{config}.pt", map_location=device))
        prev = json.load(open(f"{out}/metrics.json"))
        history, train_min = prev["history"], prev["config"]["train_minutes"]
    else:
        t0 = time.time()
        model, history = train(model, d["train"], d["val"], epochs=cfg["epochs"], batch=cfg["batch"],
                               lr=cfg["lr"], device=device, log=log)
        train_min = (time.time() - t0) / 60
        torch.save(model.state_dict(), f"{out}/model_{config}.pt")
    res, _ = evaluate_all(model, d, geom, cfg, device, f"{out}/figures", history, log)
    res["config"] = {"name": config, **cfg, "geometry": GEOMETRY, "device": device,
                     "train_minutes": round(train_min, 1)}
    res["history"] = history
    with open(f"{out}/metrics.json", "w") as f:
        json.dump(res, f, indent=2)
    log(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="quick", choices=list(CONFIGS))
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default=None)
    ap.add_argument("--eval-only", action="store_true", help="evaluate a saved model")
    a = ap.parse_args()
    main(a.config, a.out, a.device, a.eval_only)

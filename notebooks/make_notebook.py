"""Builds dbt_reconstruction_uncertainty.ipynb (run once; the .ipynb is committed)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []


def md(s):
    C.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    C.append(nbf.v4.new_code_cell(s.strip()))


md("""
# Limited-angle breast tomosynthesis: deep-learning artefact reduction with uncertainty

Digital breast tomosynthesis (DBT) reconstructs a pseudo-3D breast volume from a handful of
low-dose projections acquired over a short arc (here **9 projections over 25°**). Because the
angular range is so limited, structures smear along the depth axis (z), which is why planes
orthogonal to the detector are rarely read clinically.

This notebook implements a two-step pipeline in a 2D x-z slice:

1. **Classical reconstruction**: SIRT with the compression paddles as support constraint.
2. **Learned post-processing**: a U-Net trained on **synthetic breast-texture phantoms** removes
   limited-angle artefacts and predicts a **per-pixel uncertainty** (heteroscedastic variance +
   MC dropout).
3. **Data consistency**: a few SIRT iterations from the network output, so the final image agrees
   with the measured projections.

Then it asks the questions that matter before clinical use: is depth blur really reduced
(artefact spread function), are microcalcifications preserved, is the uncertainty calibrated,
and does it flag inputs the model was never trained on (dense breasts, low dose, metallic
biopsy clip)?
""")

md("## 1. Setup")
code("""
import os, sys, subprocess
REPO = "https://github.com/AbdGhni/dbt-limited-angle-reconstruction.git"
if not os.path.exists("src/dbtrecon"):
    if os.path.exists("dbt-limited-angle-reconstruction"):
        os.chdir("dbt-limited-angle-reconstruction")
    elif os.path.exists("dbt-limited-angle-reconstruction.zip"):   # zip uploaded to Colab
        subprocess.run(["unzip", "-q", "dbt-limited-angle-reconstruction.zip"], check=True)
        os.chdir("dbt-limited-angle-reconstruction")
    else:
        subprocess.run(["git", "clone", "-q", REPO], check=True)
        os.chdir("dbt-limited-angle-reconstruction")
sys.path.insert(0, "src")
!pip -q install -r requirements.txt
""")
code("""
import json, warnings
import numpy as np, torch, matplotlib.pyplot as plt
from IPython.display import Image, display
warnings.filterwarnings("ignore", message=".*[Ss]parse.*")

from dbtrecon.phantoms import PhantomConfig, make_phantom
from dbtrecon.geometry import LimitedAngleGeometry
from dbtrecon.models import UncertaintyUNet
from dbtrecon.train import train
from dbtrecon import run

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CONFIG = "colab" if DEVICE == "cuda" else "quick"   # 'colab' ~30-40 min on a T4/L4
cfg = run.CONFIGS[CONFIG]
print(DEVICE, CONFIG, cfg)
""")

md("""
## 2. Phantoms and acquisition geometry

Each phantom is an x-z slice of a compressed breast (attenuation in mm⁻¹ at ~20 keV):
power-law (1/f^β, β≈3) parenchymal texture thresholded into adipose/glandular tissue, skin,
optional mass and microcalcification clusters. The forward model is a sparse parallel-beam
projector over a ±12.5° arc with Poisson noise.
""")
code("""
torch.manual_seed(0)
geom = LimitedAngleGeometry(**run.GEOMETRY, device=DEVICE)
rng = np.random.default_rng(0)
img, meta = make_phantom(PhantomConfig(calc_clusters=(1, 2), p_mass=1.0), rng)
x = torch.tensor(img)[None, None].to(DEVICE)
slab = torch.tensor(meta["slab"], dtype=torch.float32)[None, None].to(DEVICE)
y = geom.measure(x, I0=2000.0)
rec = geom.sirt(y, n_iter=30, support=slab)

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].imshow(img, cmap="gray", vmin=0, vmax=0.1); ax[0].set_title("phantom (x-z slice)")
ax[1].imshow(y[0].cpu(), cmap="gray", aspect="auto"); ax[1].set_title(f"{geom.n_proj} noisy projections")
ax[1].set_xlabel("detector bin"); ax[1].set_ylabel("projection")
ax[2].imshow(rec[0, 0].cpu(), cmap="gray", vmin=0, vmax=0.1); ax[2].set_title("SIRT: depth smearing")
plt.show()
""")

md("## 3. Simulate train / validation / test and out-of-distribution sets")
code("""
d = run.simulate_all(cfg, geom, DEVICE)
{k: tuple(v["gt"].shape) for k, v in d.items()}
""")

md("""
## 4. Train the uncertainty U-Net

Input: SIRT image + paddle mask. Output: residual correction and log-variance.
MSE warm-up, then β-NLL (Seitzer et al., 2022) so the variance is learned without degrading
the mean.
""")
code("""
model = UncertaintyUNet(base=cfg["base"])
print(f"{sum(p.numel() for p in model.parameters())/1e6:.2f} M parameters")
model, history = train(model, d["train"], d["val"], epochs=cfg["epochs"], batch=cfg["batch"],
                       lr=cfg["lr"], device=DEVICE)
os.makedirs("results_colab", exist_ok=True)
torch.save(model.state_dict(), f"results_colab/model_{CONFIG}.pt")
""")

md("## 5. Evaluation")
code("""
res, preds = run.evaluate_all(model, d, geom, cfg, DEVICE, "results_colab/figures", history)
res["config"] = {"name": CONFIG, **cfg, "geometry": run.GEOMETRY, "device": DEVICE}
res["history"] = history
json.dump(res, open("results_colab/metrics.json", "w"), indent=2)

import pandas as pd
print("In-distribution test set")
display(pd.DataFrame(res["test"]).drop(columns="ground_truth_data_residual", errors="ignore").T.round(4))
print("Artefact spread function, FWHM along z (mm):", {k: round(v, 2) for k, v in res["asf_fwhm_z_mm"].items()})
""")
code("""
for f in ["02_reconstructions", "03_artefact_spread_function"]:
    display(Image(f"results_colab/figures/{f}.png"))
""")

md("""
### Is the uncertainty trustworthy?

* **Sparsification**: removing the pixels the model is least sure about should remove the
  largest errors (curve close to the oracle, small AUSE).
* **Calibration**: within each bin of predicted std, the observed RMSE should match it.
""")
code("""
print({k: round(v, 3) for k, v in res["uncertainty_test"].items()})
display(Image("results_colab/figures/04_uncertainty_calibration.png"))
""")

md("""
### Out-of-distribution inputs

The model only saw normal-to-moderate density, normal dose and no metal. A useful uncertainty
must rise when these assumptions break, especially around a metallic biopsy clip, where the
network can silently erase or invent structure.
""")
code("""
display(pd.DataFrame(res["ood"]).T.round(3))
display(Image("results_colab/figures/05_out_of_distribution.png"))
""")

md("""
## 6. Limitations and next steps

* 2D parallel-beam x-z slices; real DBT is 3D cone-beam with a moving source and detector
  physics (scatter, blur, heel effect).
* Synthetic texture only; the next step is evaluation on public data (e.g. the VICTRE
  in-silico breast phantoms or a public clinical DBT collection) and on physical phantoms.
* Data consistency is a few SIRT iterations; unrolled or plug-and-play schemes that alternate
  the network and the physics would be the natural extension.
* Calibration is measured globally; a clinical study would need lesion-level metrics (reader
  study or model observers for calcification detectability).
""")

md("## 7. Save results to Google Drive (optional)")
code("""
try:
    from google.colab import drive
    drive.mount("/content/drive")
    !mkdir -p /content/drive/MyDrive/dbt-limited-angle-reconstruction
    !cp -r results_colab /content/drive/MyDrive/dbt-limited-angle-reconstruction/
    print("saved to MyDrive/dbt-limited-angle-reconstruction/results_colab")
except ImportError:
    print("not running on Colab")
""")

nb["cells"] = C
nb["metadata"] = {"accelerator": "GPU", "colab": {"provenance": []},
                  "kernelspec": {"name": "python3", "display_name": "Python 3"}}
nbf.write(nb, "notebooks/dbt_reconstruction_uncertainty.ipynb")
print("ok")

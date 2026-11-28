# Limited-angle breast tomosynthesis: deep-learning artefact reduction with calibrated uncertainty

Digital breast tomosynthesis (DBT) rebuilds a pseudo-3D breast from a few low-dose projections taken
over a short arc. With so little angular range, structures smear in depth, and planes orthogonal to
the detector are rarely read. This project studies that problem end to end on a 2D x-z slice:

1. **Physics**: synthetic breast-texture phantoms, a sparse limited-angle projector
   (9 projections over 25°, Poisson noise) and SIRT reconstruction with the compression paddles as
   support constraint.
2. **Learning**: a U-Net trained on synthetic phantoms removes limited-angle artefacts and predicts a
   per-pixel uncertainty (heteroscedastic variance trained with β-NLL + MC dropout).
3. **Data consistency**: a few SIRT iterations from the network output, so the final image agrees
   with the measured projections.
4. **Reliability**: depth resolution, microcalcification contrast, uncertainty calibration and
   behaviour on inputs never seen in training (dense breasts, low dose, metallic biopsy clip).

**[Interactive demo](https://abdghni.github.io/dbt-limited-angle-reconstruction/)**: drag a slider between the classical and the learned reconstruction, overlay the uncertainty map and plot depth profiles, on 16 cases including dense breasts, low dose and a metallic clip.

![reconstructions](results/figures/02_reconstructions.png)

## Results (Colab GPU run: 8,000 training phantoms, 60 epochs, 1.89 M parameters, ~1 h on a T4)

In-distribution test set (300 phantoms). PSNR peak = glandular attenuation, computed between the paddles.

| Method | PSNR (dB) | SSIM | Depth FWHM of a point (mm) | Calcification contrast kept | Data residual |
| --- | --- | --- | --- | --- | --- |
| SIRT (classical) | 12.2 | 0.31 | 4.9 | 0.06 | 0.021 |
| CNN | **17.9** | **0.70** | **1.0** | 0.25 | 0.030 |
| CNN + data consistency | **17.9** | 0.65 | **1.0** | 0.26 | 0.023 |

The data residual of the ground truth itself against the noisy measurements (the noise floor) is
about 0.029. SIRT fits the noise, the CNN alone sits at the floor, and 5 SIRT iterations push it back
towards the measurements at the cost of some re-injected noise (lower SSIM).

![artefact spread function](results/figures/03_artefact_spread_function.png)

**Uncertainty (in distribution).** Spearman correlation between predicted std and absolute error:
**0.84**. 95 % interval coverage: **95.1 %**. Normalised AUSE: 0.15. Calibration follows the
diagonal except in the top decile (calcifications, tissue edges), where errors are under-estimated.

![uncertainty](results/figures/04_uncertainty_calibration.png)

**Out of distribution.** Mean predicted std rises by 8 % on dense breasts and 18 % at low dose. At low
dose the network produces calcification-like specks that do not exist; the uncertainty map lights up on
exactly those specks. A metallic biopsy clip, never seen in training, is smeared by SIRT and only
partly corrected by the CNN, but the predicted std on clip pixels is **42 times** the std elsewhere,
and std alone separates clip pixels from the rest with an AUROC of **0.994**.

| Set | PSNR SIRT (dB) | PSNR CNN (dB) | Mean std (mm⁻¹) |
| --- | --- | --- | --- |
| Test (in distribution) | 12.2 | 17.9 | 0.0066 |
| Dense breasts (60-80 % glandular) | 11.5 | 17.5 | 0.0071 |
| Low dose (4-10x fewer photons) | 11.2 | 16.1 | 0.0078 |
| Biopsy clip (outside the clip) | 11.6 | 16.4 | 0.0091 |

![out of distribution](results/figures/05_out_of_distribution.png)

**What does not work yet.** Microcalcification contrast stays far below the truth: the network keeps
a quarter of it (median 0.25, vs 0.06 for SIRT). With 9 projections over 25°, a one-pixel
calcification is spread in depth and the network trades its peak for a smoother image. This is the
metric a clinical version would have to fix first, with a lesion-aware loss or more projections.

The figures in `results/figures` and the weights in `results/` come from the CPU `quick` run
(1,000 phantoms, 14 epochs: PSNR 17.2 dB, depth FWHM 1.8 mm, Spearman 0.76, clip AUROC 0.99),
whose numbers are in [`results/metrics.json`](results/metrics.json). The GPU run above is the
executed Colab notebook, with its own figures.

## Run it

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m dbtrecon.run --config quick   # CPU, ~15 min
PYTHONPATH=src python -m dbtrecon.run --config colab   # GPU, ~1 h on a T4
PYTHONPATH=src python -m dbtrecon.run --config quick --eval-only   # re-evaluate a saved model
```

Or open [`notebooks/dbt_reconstruction_uncertainty.ipynb`](notebooks/dbt_reconstruction_uncertainty.ipynb)
in Google Colab (GPU runtime): it clones the repo (or unzips an uploaded copy), simulates, trains,
evaluates, and can save the results to Google Drive.

## Layout

```
src/dbtrecon/
  phantoms.py   power-law breast texture, skin, masses, calcifications, biopsy clip (mm^-1, ~20 keV)
  geometry.py   sparse limited-angle projector, Poisson acquisition, SIRT with support constraint
  data.py       phantom -> noisy projections -> SIRT datasets (train / val / test / OOD / point)
  models.py     U-Net (residual + log-variance heads, MC dropout), beta-NLL loss
  train.py      MSE warm-up, then beta-NLL
  evaluate.py   PSNR/SSIM, data residual, artefact spread function, calcification contrast,
                sparsification / calibration / coverage
  figures.py, run.py
notebooks/      Colab notebooks (repo-based, and a self-contained version)
scripts/        export_demo.py: precomputed cases for the web demo
docs/           static web demo (GitHub Pages)
results/        metrics.json, figures, trained weights of the quick run
```

## Modelling choices and limits

* **2D parallel beam in the x-z plane.** Real DBT is 3D cone-beam with a moving source, detector
  blur and scatter. The x-z plane is where limited-angle artefacts are worst, so it isolates the
  core difficulty at a cost that fits a laptop.
* **Synthetic training data.** Artefact-free clinical DBT ground truth does not exist, which is why
  synthetic breast-texture phantoms are a credible training source. The next step is testing on
  VICTRE in-silico breasts and on a public clinical DBT collection.
* **Prior on the compressed thickness.** The paddle positions are known on a real system; every
  method, SIRT included, gets them.
* **Data consistency** is a few SIRT iterations. Unrolled or plug-and-play schemes alternating the
  network and the physics are the natural extension.

## References

* A. Quillent, V. Bismuth, I. Bloch, C. Kervazo, S. Ladjal, *A deep learning method trained on
  synthetic data for digital breast tomosynthesis reconstruction*, MIDL 2023 (PMLR 227).
* A. Quillent et al., *Deep-learning uncertainty estimation for data-consistent breast
  tomosynthesis reconstruction*.
* M. Seitzer et al., *On the pitfalls of heteroscedastic uncertainty estimation with probabilistic
  neural networks*, ICLR 2022 (β-NLL).
* A. Burgess et al., *Human observer detection experiments with mammograms and power-law noise*,
  Medical Physics 2001 (1/f^β breast texture).

## Author

Ghani Abdullah, Data & AI engineering student (ECE Paris) with a pre-clinical medicine background.

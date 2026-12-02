# Autoencoders, Explained

**A short, figure-rich walkthrough of autoencoders: the encoder–bottleneck–decoder idea, denoising of signals and images, inpainting, a tiny U-Net, latent-space visualisation and clustering, anomaly detection, variational generation, a few classical variants, and the same ideas applied to a small set of drug molecules. 15 notebooks, all runnable in your browser on Google Colab or on your own machine.**

[![CI](https://github.com/hentablihamza/autoencoders-explained/actions/workflows/ci.yml/badge.svg)](https://github.com/hentablihamza/autoencoders-explained/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/01_what_is_an_autoencoder.ipynb)

## Why this repo

An autoencoder is a network that tries to copy its input, but is forced to pass the data through a narrow **bottleneck**. That squeeze is what makes the model useful: it has to learn the structure of the data, not just memorise pixels.

Most explanations stop at a diagram, or jump straight to a large image dataset and a GPU. This one is **short and visual**:

- the architecture is drawn, then built in PyTorch, and the effect of bottleneck size (2, 8, 32) is measured on handwritten digits;
- the same idea denoises 1-D signals and 16×16 digits, fills in missing patches, and is compared with a tiny **U-Net**;
- the latent codes are plotted in 2-D and 3-D, clustered, and used as an anomaly score;
- a **variational** autoencoder samples new digits and morphs one into another;
- the same recipes are repeated on **200 well-known drugs**, with Morgan fingerprints and a character-level SMILES VAE.

No GPU, no downloads, no API keys. Digits come from scikit-learn’s bundled `load_digits`; test photographs come from scikit-image; molecules live in `data/molecules.csv`. Every model is sized to train in well under a minute on a laptop CPU.

## Which autoencoder for which problem

| If you want to… | Use | Notebook |
|---|---|---|
| Compress and reconstruct | Vanilla autoencoder (dense or conv) | 02, 04 |
| Remove noise from a signal or image | Denoising autoencoder | 03, 04 |
| Fill in missing patches or bits | Inpainting / completing autoencoder | 05, 13 |
| Keep fine spatial detail | U-Net (skips around the bottleneck) | 06 |
| Plot or cluster a compact representation | Bottleneck codes (2-D / 8-D) | 07, 08, 12 |
| Flag unusual inputs | Reconstruction-error score | 09, 14 |
| Sample or interpolate new examples | Variational autoencoder | 10, 15 |
| Learn structure without a narrow bottleneck | Sparse or contractive autoencoder | 11 |
| Reuse the encoder as features | Frozen encoder + linear head | 11 |
| Apply any of the above to molecules | Fingerprint AE or SMILES VAE | 12–15 |

## The story in figures

**1. The idea.** An encoder $f$ maps $x$ to a short code $z$; a decoder $g$ maps $z$ back to a reconstruction $\hat{x}$. A tight bottleneck is what forces the network to learn structure.

| The architecture | Why the bottleneck matters |
|---|---|
| ![architecture](docs/figures/01_architecture.png) | ![bottleneck](docs/figures/01_bottleneck.png) |

**2. The powers.** Denoising, inpainting, skip connections, latent maps, anomaly scores, generation, and the same ideas on molecules.

![powers](docs/figures/01_powers.png)

**3. A wider bottleneck reconstructs more sharply.** The same test digits, after training with a 2-, 8- or 32-dimensional code.

![bottleneck comparison](docs/figures/02_bottleneck_comparison.png)

**4. U-Net vs. a plain autoencoder.** Skip connections let fine detail take a shortcut around the bottleneck — especially useful when a patch of the image is missing.

| The architectures | Same masks, both models |
|---|---|
| ![U-Net vs autoencoder](docs/figures/06_unet_vs_ae.png) | ![inpainting comparison](docs/figures/06_recon_compare.png) |

**5. The latent codes, next to PCA and t-SNE.** The autoencoder is non-linear *and* a function you can apply to a new image.

![autoencoder vs PCA vs t-SNE](docs/figures/07_ae_pca_tsne.png)

**6. Anomaly detection by reconstruction error.** A model trained only on digits 0–6 tends to reconstruct 7, 8 and 9 more poorly.

![anomaly histogram](docs/figures/09_error_hist.png)

**7. A variational autoencoder** stores a *distribution* over codes, not a single point, so you can sample and interpolate.

| The VAE | The reparameterization trick |
|---|---|
| ![VAE](docs/figures/10_vae.png) | ![reparameterization](docs/figures/10_reparameterization.png) |

**8. Molecules.** A fingerprint autoencoder compresses Morgan bits into a map of drug classes, which we compare with Tanimoto similarity. A tiny character-level SMILES VAE is an honest, limited demo of molecular generation.

| 2-D map of drug classes | Latent distance vs. Tanimoto |
|---|---|
| ![fingerprint latent](docs/figures/12_latent_2d.png) | ![tanimoto vs latent](docs/figures/12_tanimoto_vs_latent.png) |

## Who this is for

- **Students and researchers** who want a concrete, runnable picture of autoencoders, not just the formula.
- **Cheminformaticians** who already use fingerprints and want to see the same architecture on a tiny, honest set of drugs.
- **Teachers** who need a short lecture module with figures that come from executed code.

You need basic Python, NumPy and a little PyTorch. The chemistry notebooks also use RDKit.

## Syllabus

Click a badge to open a notebook in Colab, or browse [`notebooks/`](notebooks).

**Part A — Core ideas**

| # | Notebook | You will… | Colab |
|---|----------|-----------|-------|
| 01 | [What is an autoencoder?](notebooks/01_what_is_an_autoencoder.ipynb) | Name the encoder, bottleneck and decoder, and see why compression forces structure | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/01_what_is_an_autoencoder.ipynb) |
| 02 | [Your first autoencoder](notebooks/02_first_autoencoder.ipynb) | Train a dense autoencoder on digits, compare reconstructions, and vary the bottleneck size | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/02_first_autoencoder.ipynb) |

**Part B — The powers**

| # | Notebook | You will… | Colab |
|---|----------|-----------|-------|
| 03 | [Denoising signals](notebooks/03_denoising_signals.ipynb) | Clean noisy sine and ECG-like waves with a 1-D conv autoencoder, versus a moving average | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/03_denoising_signals.ipynb) |
| 04 | [Image reconstruction and denoising](notebooks/04_image_reconstruction_and_denoising.ipynb) | Remove Gaussian and salt-and-pepper noise from digits, plus a one-photograph demo | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/04_image_reconstruction_and_denoising.ipynb) |
| 05 | [Inpainting](notebooks/05_inpainting.ipynb) | Mask random patches on digits and train a convolutional autoencoder to fill them in | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/05_inpainting.ipynb) |
| 06 | [U-Net](notebooks/06_unet.ipynb) | Add skip connections and compare a tiny U-Net with a plain autoencoder on the same masks | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/06_unet.ipynb) |
| 07 | [Dimension reduction and plotting](notebooks/07_dimension_reduction.ipynb) | Plot 2-D and 3-D latent spaces and put them next to PCA and t-SNE | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/07_dimension_reduction.ipynb) |
| 08 | [Clustering in latent space](notebooks/08_clustering.ipynb) | Run k-means on latent codes versus raw pixels, scored with ARI and NMI | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/08_clustering.ipynb) |
| 09 | [Anomaly detection](notebooks/09_anomaly_detection.ipynb) | Train on “normal” digits only and flag unseen digits by reconstruction error | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/09_anomaly_detection.ipynb) |
| 10 | [Variational autoencoders and generation](notebooks/10_variational_autoencoder.ipynb) | Train a VAE, sample new digits, draw a latent grid, and morph one digit into another | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/10_variational_autoencoder.ipynb) |
| 11 | [Other variants](notebooks/11_other_variants.ipynb) | Try a sparse autoencoder, a contractive penalty, and a frozen encoder as a classifier | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/11_other_variants.ipynb) |

**Part C — Molecules**

| # | Notebook | You will… | Colab |
|---|----------|-----------|-------|
| 12 | [A fingerprint autoencoder](notebooks/12_fingerprint_autoencoder.ipynb) | Compress Morgan fingerprints of 200 drugs, plot classes, and compare with Tanimoto | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/12_fingerprint_autoencoder.ipynb) |
| 13 | [Denoising and completing fingerprints](notebooks/13_denoising_fingerprints.ipynb) | Flip or drop bits and recover the clean fingerprint | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/13_denoising_fingerprints.ipynb) |
| 14 | [Molecular anomaly detection](notebooks/14_molecular_anomaly_detection.ipynb) | Score non-drug-like molecules by reconstruction error, with clear limits | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/14_molecular_anomaly_detection.ipynb) |
| 15 | [A small SMILES VAE](notebooks/15_smiles_vae.ipynb) | Train a tiny character-level VAE, check validity with RDKit, and interpolate two drugs | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hentablihamza/autoencoders-explained/blob/main/notebooks/15_smiles_vae.ipynb) |

## How to run

The notebooks are already executed, with outputs and figures saved, so you can read them as a worked example. You can also restart the kernel and run all cells yourself; every model is sized to retrain on a laptop CPU in well under a minute.

**Google Colab.** Open any notebook from the table above. The first cell installs what is missing and clones this repository so the shared helper is on the path.

**Locally.**

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
jupyter notebook notebooks/01_what_is_an_autoencoder.ipynb
```

CPU PyTorch is enough. On a typical laptop each notebook finishes in a few minutes; most trained models take well under a minute. Notebook 15 (the SMILES VAE) is the longest training run, usually a few tens of seconds for 60 epochs.

Plotly (and pandas) are optional and used only for the interactive 3-D scatter in notebook 07. If they are not installed, that cell falls back to a matplotlib 3-D view.

## Repository layout

```text
ae_utils.py           reusable models, datasets, training loops and diagrams
notebooks/            the fifteen course notebooks
data/molecules.csv    200 hand-picked drugs (see data/README.md)
data/non_drugs.csv    a small contrast set for anomaly detection
docs/figures/         conceptual diagrams and the result figures shown in this README
```

## Author

**Hamza Hentabli, Ph.D.**
- Google Scholar: https://scholar.google.com/citations?user=-7dUlnMAAAAJ
- ORCID: [0000-0002-9530-2815](https://orcid.org/0000-0002-9530-2815)
- LinkedIn: https://www.linkedin.com/in/hentabli-hamza/

### Related repositories

- [siamese-networks-explained](https://github.com/hentablihamza/siamese-networks-explained) — Siamese networks for similarity learning, with a small chemistry example
- [fingerprint-similarity-guide](https://github.com/hentablihamza/fingerprint-similarity-guide) — which molecular fingerprint and similarity metric to use, backed by benchmarks
- [gnn-for-molecules](https://github.com/hentablihamza/gnn-for-molecules) — graph neural networks for molecules
- [practical-cheminformatics-course](https://github.com/hentablihamza/practical-cheminformatics-course) — hands-on cheminformatics with RDKit
- [practical-nlp-course](https://github.com/hentablihamza/practical-nlp-course) — a hands-on course in classical natural language processing
- [attention-explained](https://github.com/hentablihamza/attention-explained) — the attention mechanism and transformers, step by step

## Citation

If you use these materials, please cite them via [`CITATION.cff`](CITATION.cff) (GitHub’s
“Cite this repository” button).

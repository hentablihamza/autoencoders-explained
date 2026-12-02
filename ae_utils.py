"""Shared helpers for *Autoencoders, Explained*.

The notebooks re-derive each idea step by step. This module keeps the
models, the small datasets, the training loops and a consistent plotting
style in one place so every figure in the repo is drawn the same way.
"""
from __future__ import annotations

import os
import random
from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Folder where `save_fig` writes the course figures (created if missing).
DOCS_DIR = os.path.join("docs", "figures")
DATA_DIR = os.path.join("data")

# A small, consistent palette used by every notebook.
COLORS = {
    "encoder": "#2C5F8A",
    "encoder_fill": "#D6E6F2",
    "bottleneck": "#6C4B9B",
    "bottleneck_fill": "#E8DFF3",
    "decoder": "#1B7A6E",
    "decoder_fill": "#D4EFEA",
    "noise": "#C45C26",
    "noise_fill": "#F4D7C8",
    "skip": "#C9A227",
    "skip_fill": "#F3E6B3",
    "anomaly": "#B42318",
    "ok": "#2A9D8F",
    "pos": "#2A9D8F",
    "neg": "#E76F51",
    "bg": "#F7F7F5",
    "text": "#1D1D1B",
    "muted": "#5C5C5C",
    "line": "#B0B0B0",
    "box": "#333333",
    "accent": "#3D5A80",
}


# --------------------------------------------------------------------------- setup
def set_docs_dir(path: str) -> None:
    """Folder where `save_fig` writes figures (created if missing)."""
    global DOCS_DIR
    DOCS_DIR = path
    os.makedirs(DOCS_DIR, exist_ok=True)


def set_data_dir(path: str) -> None:
    """Folder containing molecules.csv and non_drugs.csv."""
    global DATA_DIR
    DATA_DIR = path


def save_fig(fig, name: str, dpi: int = 140) -> str:
    """Save a figure into docs/figures/ so the README can show it."""
    os.makedirs(DOCS_DIR, exist_ok=True)
    path = os.path.join(DOCS_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    return path


def set_seed(seed: int = 0) -> None:
    """Make numpy, random and torch reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def set_plot_style() -> None:
    """Clean default matplotlib style for every notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 100,
            "savefig.dpi": 140,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": 11,
        }
    )


def get_device() -> torch.device:
    """CPU is enough for every model in this repo; use CUDA if present."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --------------------------------------------------------------------------- data: digits, signals, images
def load_digits_normalized():
    """8×8 handwritten digits, pixels scaled to [0, 1].

    Returns
    -------
    images : ndarray, shape (1797, 8, 8)
    labels : ndarray, shape (1797,)
    """
    from sklearn.datasets import load_digits

    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0
    labels = digits.target.astype(int)
    return images, labels


def upsample_digits(images: np.ndarray, size: int = 16) -> np.ndarray:
    """Nearest-neighbour resize of a stack of greyscale images to `size`×`size`."""
    # images: (N, H, W)
    n, h, w = images.shape
    if h == size and w == size:
        return images
    # vectorised nearest-neighbour via indexing
    rows = (np.linspace(0, h - 1, size) + 0.5).astype(int)
    cols = (np.linspace(0, w - 1, size) + 0.5).astype(int)
    rows = np.clip(rows, 0, h - 1)
    cols = np.clip(cols, 0, w - 1)
    return images[:, rows][:, :, cols]


def make_sine(length: int = 128, freq: float = 3.0, phase: float = 0.0,
              amplitude: float = 1.0) -> np.ndarray:
    """A single sine wave on [0, 1), values typically in [-1, 1]."""
    t = np.linspace(0.0, 1.0, length, endpoint=False, dtype=np.float32)
    return (amplitude * np.sin(2 * np.pi * freq * t + phase)).astype(np.float32)


def make_ecg_like(length: int = 128, n_beats: int = 2,
                  rng: np.random.Generator | None = None) -> np.ndarray:
    """A toy ECG-shaped wave: P, QRS and T waves as Gaussians. Not a real ECG."""
    if rng is None:
        rng = np.random.default_rng(0)
    t = np.linspace(0.0, 1.0, length, endpoint=False, dtype=np.float32)
    sig = np.zeros(length, dtype=np.float32)
    # slight jitter so a dataset is not 200 identical copies
    width_scale = float(rng.uniform(0.9, 1.1))
    amp_scale = float(rng.uniform(0.85, 1.15))
    for i in range(n_beats):
        center = (i + 0.45 + float(rng.uniform(-0.03, 0.03))) / n_beats
        def g(mu, s, a):
            return a * np.exp(-0.5 * ((t - mu) / (s * width_scale)) ** 2)
        sig += g(center - 0.12 / n_beats, 0.018, 0.15 * amp_scale)
        sig += g(center - 0.025 / n_beats, 0.008, -0.20 * amp_scale)
        sig += g(center, 0.007, 1.00 * amp_scale)
        sig += g(center + 0.020 / n_beats, 0.010, -0.30 * amp_scale)
        sig += g(center + 0.10 / n_beats, 0.025, 0.28 * amp_scale)
    return sig.astype(np.float32)


def make_signal_dataset(n_sine: int = 80, n_ecg: int = 80, length: int = 128,
                        rng: np.random.Generator | None = None):
    """A tiny 1-D dataset: random sines and ECG-like beats.

    Returns
    -------
    signals : ndarray, shape (n_sine + n_ecg, length)
    labels  : ndarray of str ('sine' or 'ecg')
    """
    if rng is None:
        rng = np.random.default_rng(0)
    sines = []
    for _ in range(n_sine):
        freq = float(rng.uniform(1.5, 6.0))
        phase = float(rng.uniform(0, 2 * np.pi))
        amp = float(rng.uniform(0.6, 1.0))
        sines.append(make_sine(length, freq=freq, phase=phase, amplitude=amp))
    ecgs = [make_ecg_like(length, n_beats=int(rng.integers(2, 4)), rng=rng)
            for _ in range(n_ecg)]
    signals = np.stack(sines + ecgs, axis=0)
    labels = np.array(["sine"] * n_sine + ["ecg"] * n_ecg)
    return signals, labels


def add_gaussian_noise(x: np.ndarray, std: float = 0.25,
                       rng: np.random.Generator | None = None,
                       clip: tuple[float, float] | None = None) -> np.ndarray:
    """Add i.i.d. Gaussian noise. `clip` is (low, high), or None to leave range free."""
    if rng is None:
        rng = np.random.default_rng(0)
    y = x + rng.normal(0.0, std, size=x.shape).astype(x.dtype)
    if clip is not None:
        y = np.clip(y, clip[0], clip[1])
    return y.astype(x.dtype)


def add_salt_pepper(x: np.ndarray, amount: float = 0.1,
                    rng: np.random.Generator | None = None,
                    low: float = 0.0, high: float = 1.0) -> np.ndarray:
    """Set a random fraction of entries to `low` (pepper) or `high` (salt)."""
    if rng is None:
        rng = np.random.default_rng(0)
    y = x.copy()
    n = y.size
    n_flip = int(round(amount * n))
    if n_flip <= 0:
        return y
    idx = rng.choice(n, size=n_flip, replace=False)
    # half salt, half pepper
    mid = n_flip // 2
    flat = y.reshape(-1)
    flat[idx[:mid]] = high
    flat[idx[mid:]] = low
    return y


def random_patch_mask(images: np.ndarray, patch_size: int = 3, n_patches: int = 1,
                      rng: np.random.Generator | None = None):
    """Mask random square patches in a stack of images.

    Parameters
    ----------
    images : ndarray, shape (N, H, W)
    Returns
    -------
    masked : same shape, missing pixels set to 0
    mask   : same shape, 1 = visible, 0 = missing
    """
    if rng is None:
        rng = np.random.default_rng(0)
    n, h, w = images.shape
    mask = np.ones_like(images, dtype=np.float32)
    ps = min(patch_size, h, w)
    for i in range(n):
        for _ in range(n_patches):
            r = int(rng.integers(0, h - ps + 1))
            c = int(rng.integers(0, w - ps + 1))
            mask[i, r:r + ps, c:c + ps] = 0.0
    masked = images * mask
    return masked, mask


def load_classic_image(name: str = "camera", size: int = 64) -> np.ndarray:
    """A bundled scikit-image test photograph, greyscale, resized, in [0, 1].

    Allowed names: 'camera', 'coins', 'astronaut', 'moon'. No downloads.
    """
    from skimage import data, color, transform

    loaders = {
        "camera": data.camera,
        "coins": data.coins,
        "moon": data.moon,
        "astronaut": lambda: color.rgb2gray(data.astronaut()),
    }
    if name not in loaders:
        raise ValueError(
            f"Unknown image {name!r}. Choose one of: {sorted(loaders)}."
        )
    img = np.asarray(loaders[name](), dtype=np.float32)
    if img.ndim == 3:
        img = color.rgb2gray(img).astype(np.float32)
    # scikit-image camera/coins/moon are 0..255; astronaut grey is already 0..1
    if img.max() > 1.5:
        img = img / 255.0
    img = np.clip(img, 0.0, 1.0)
    if size is not None and (img.shape[0] != size or img.shape[1] != size):
        img = transform.resize(img, (size, size), order=1, anti_aliasing=True,
                               preserve_range=True).astype(np.float32)
        img = np.clip(img, 0.0, 1.0)
    return img


# --------------------------------------------------------------------------- data: molecules
def load_molecules(path: str | None = None, which: str = "drugs"):
    """Load the bundled SMILES table.

    Parameters
    ----------
    which : 'drugs' or 'non_drugs'
    Returns
    -------
    names, classes, smiles : lists
    mols : list of RDKit molecules
    """
    import csv
    from rdkit import Chem

    if path is None:
        filename = "molecules.csv" if which == "drugs" else "non_drugs.csv"
        path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(path):
            # try repo-root relative to this file
            here = os.path.dirname(os.path.abspath(__file__))
            alt = os.path.join(here, "data", filename)
            if os.path.exists(alt):
                path = alt
    names, classes, smiles, mols = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            mol = Chem.MolFromSmiles(row["smiles"])
            if mol is None:
                continue
            names.append(row["name"])
            classes.append(row["drug_class"])
            smiles.append(row["smiles"])
            mols.append(mol)
    return names, classes, smiles, mols


def morgan_fingerprints(mols, n_bits: int = 1024, radius: int = 2) -> np.ndarray:
    """Morgan (ECFP-like) fingerprints as a float array of shape (N, n_bits)."""
    from rdkit.Chem import AllChem, rdFingerprintGenerator

    # RDKit 2024+ prefers the generator API; fall back if needed.
    try:
        gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
        fps = [gen.GetFingerprint(m) for m in mols]
    except Exception:
        fps = [AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits) for m in mols]
    arr = np.zeros((len(fps), n_bits), dtype=np.float32)
    for i, fp in enumerate(fps):
        on = fp.GetOnBits()
        if on:
            arr[i, list(on)] = 1.0
    return arr


def tanimoto(a: np.ndarray, b: np.ndarray) -> float:
    """Tanimoto similarity of two 0/1 (or float bit) vectors."""
    inter = np.minimum(a, b).sum()
    union = np.maximum(a, b).sum()
    if union == 0:
        return 1.0
    return float(inter / union)


def pairwise_tanimoto(fps: np.ndarray) -> np.ndarray:
    """All-pairs Tanimoto matrix, shape (N, N)."""
    # fps is 0/1, so Tanimoto = (a·b) / (|a|+|b|-a·b)
    dots = fps @ fps.T
    sizes = fps.sum(axis=1, keepdims=True)
    denom = sizes + sizes.T - dots
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(denom > 0, dots / denom, 1.0)
    np.fill_diagonal(t, 1.0)
    return t.astype(np.float32)


# --------------------------------------------------------------------------- models
class DenseAutoencoder(nn.Module):
    """A tiny fully-connected autoencoder, default input is a flattened 8×8 digit."""

    def __init__(self, input_dim: int = 64, hidden: int = 32, latent: int = 8):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x.reshape(x.size(0), -1))

    def decode(self, z: torch.Tensor, shape=None) -> torch.Tensor:
        rec = self.decoder(z)
        if shape is not None:
            rec = rec.reshape(shape)
        return rec

    def forward(self, x: torch.Tensor):
        shape = x.shape
        z = self.encode(x)
        rec = self.decode(z, shape)
        return rec, z


class ConvAutoencoder(nn.Module):
    """A small convolutional autoencoder for single-channel square images.

    Works at 8×8 (digits) or 16×16 (upsampled digits / patches). Two
    stride-2 downsamples, a linear bottleneck, then two ConvTranspose ups.
    """

    def __init__(self, latent: int = 8, img_size: int = 8, hidden: int = 16):
        super().__init__()
        if img_size not in (8, 16, 32, 64):
            raise ValueError("img_size must be 8, 16, 32 or 64")
        self.img_size = img_size
        self.latent_dim = latent
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # /2
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(8, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # /4
        )
        spatial = img_size // 4
        self.flat_dim = hidden * spatial * spatial
        self.to_latent = nn.Linear(self.flat_dim, latent)
        self.from_latent = nn.Linear(latent, self.flat_dim)
        self.hidden = hidden
        self.spatial = spatial
        self.dec2 = nn.Sequential(
            nn.ConvTranspose2d(hidden, 8, kernel_size=2, stride=2),
            nn.ReLU(),
        )
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(8, 1, kernel_size=2, stride=2),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.enc2(self.enc1(x))
        return self.to_latent(h.reshape(h.size(0), -1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).reshape(z.size(0), self.hidden, self.spatial, self.spatial)
        rec = self.dec1(self.dec2(h))
        return rec

    def forward(self, x: torch.Tensor):
        squeezed = x.dim() == 3
        if squeezed:
            x = x.unsqueeze(1)
        z = self.encode(x)
        rec = self.decode(z)
        if squeezed:
            rec = rec.squeeze(1)
        return rec, z


class Conv1DAutoencoder(nn.Module):
    """A tiny 1-D convolutional autoencoder for signals of fixed length."""

    def __init__(self, length: int = 128, latent: int = 8, hidden: int = 16):
        super().__init__()
        self.length = length
        self.latent_dim = latent
        self.enc = nn.Sequential(
            nn.Conv1d(1, 8, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(8, hidden, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        self.spatial = length // 4
        self.hidden = hidden
        self.flat_dim = hidden * self.spatial
        self.to_latent = nn.Linear(self.flat_dim, latent)
        self.from_latent = nn.Linear(latent, self.flat_dim)
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(hidden, 8, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose1d(8, 1, kernel_size=2, stride=2),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        h = self.enc(x)
        return self.to_latent(h.reshape(h.size(0), -1))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.from_latent(z).reshape(z.size(0), self.hidden, self.spatial)
        rec = self.dec(h)
        return rec

    def forward(self, x: torch.Tensor):
        squeezed = x.dim() == 2
        if squeezed:
            x = x.unsqueeze(1)
        z = self.encode(x)
        rec = self.decode(z)
        if squeezed:
            rec = rec.squeeze(1)
        return rec, z


class TinyUNet(nn.Module):
    """A two-level U-Net for single-channel images (8, 16 or 32).

    Skip connections concatenate encoder feature maps to the matching
    decoder stage, which is the whole point of the comparison with a
    plain convolutional autoencoder.
    """

    def __init__(self, img_size: int = 16, hidden: int = 8):
        super().__init__()
        self.img_size = img_size
        self.enc1 = nn.Sequential(
            nn.Conv2d(1, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.down1 = nn.MaxPool2d(2)
        self.enc2 = nn.Sequential(
            nn.Conv2d(hidden, hidden * 2, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.down2 = nn.MaxPool2d(2)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(hidden * 2, hidden * 2, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.up2 = nn.ConvTranspose2d(hidden * 2, hidden * 2, kernel_size=2, stride=2)
        self.dec2 = nn.Sequential(
            nn.Conv2d(hidden * 2 + hidden * 2, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.up1 = nn.ConvTranspose2d(hidden, hidden, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv2d(hidden + hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        squeezed = x.dim() == 3
        if squeezed:
            x = x.unsqueeze(1)
        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))
        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        rec = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        # a dummy latent (flattened bottleneck) so the API matches the AE
        z = b.reshape(b.size(0), -1)
        if squeezed:
            rec = rec.squeeze(1)
        return rec, z


class VariationalAutoencoder(nn.Module):
    """A dense VAE for flattened 8×8 digits (or any fixed input_dim)."""

    def __init__(self, input_dim: int = 64, hidden: int = 32, latent: int = 2):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent
        self.enc = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
        )
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.dec = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, input_dim),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor):
        h = self.enc(x.reshape(x.size(0), -1))
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, shape=None) -> torch.Tensor:
        rec = self.dec(z)
        if shape is not None:
            rec = rec.reshape(shape)
        return rec

    def forward(self, x: torch.Tensor):
        shape = x.shape
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        rec = self.decode(z, shape)
        return rec, mu, logvar, z


class FingerprintAutoencoder(nn.Module):
    """MLP autoencoder for binary Morgan fingerprints."""

    def __init__(self, n_bits: int = 1024, hidden: int = 128, latent: int = 8):
        super().__init__()
        self.n_bits = n_bits
        self.latent_dim = latent
        self.encoder = nn.Sequential(
            nn.Linear(n_bits, hidden),
            nn.ReLU(),
            nn.Linear(hidden, latent),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_bits),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor):
        z = self.encoder(x)
        rec = self.decoder(z)
        return rec, z


class SmilesVocab:
    """A character-level vocabulary built from a list of SMILES strings."""

    PAD, SOS, EOS = "<pad>", "<sos>", "<eos>"

    def __init__(self, smiles_list):
        chars = sorted({ch for s in smiles_list for ch in s})
        self.itos = [self.PAD, self.SOS, self.EOS] + chars
        self.stoi = {ch: i for i, ch in enumerate(self.itos)}
        self.pad_idx = 0
        self.sos_idx = 1
        self.eos_idx = 2

    def __len__(self):
        return len(self.itos)

    def encode(self, smiles: str, max_len: int) -> list[int]:
        ids = [self.sos_idx] + [self.stoi[ch] for ch in smiles if ch in self.stoi] + [self.eos_idx]
        ids = ids[:max_len]
        ids += [self.pad_idx] * (max_len - len(ids))
        return ids

    def decode(self, ids) -> str:
        chars = []
        for i in ids:
            i = int(i)
            if i == self.pad_idx or i == self.sos_idx:
                continue
            if i == self.eos_idx:
                break
            if 0 <= i < len(self.itos):
                chars.append(self.itos[i])
        return "".join(chars)


class SmilesVAE(nn.Module):
    """A tiny character-level GRU VAE for SMILES strings."""

    def __init__(self, vocab_size: int, embed: int = 32, hidden: int = 64,
                 latent: int = 16, pad_idx: int = 0):
        super().__init__()
        self.latent_dim = latent
        self.pad_idx = pad_idx
        self.hidden = hidden
        self.embed = nn.Embedding(vocab_size, embed, padding_idx=pad_idx)
        self.encoder = nn.GRU(embed, hidden, batch_first=True)
        self.mu = nn.Linear(hidden, latent)
        self.logvar = nn.Linear(hidden, latent)
        self.z2h = nn.Linear(latent, hidden)
        self.decoder = nn.GRU(embed, hidden, batch_first=True)
        self.out = nn.Linear(hidden, vocab_size)

    def encode(self, tokens: torch.Tensor, lengths=None):
        emb = self.embed(tokens)
        if lengths is not None:
            packed = nn.utils.rnn.pack_padded_sequence(
                emb, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            _, h = self.encoder(packed)
        else:
            _, h = self.encoder(emb)
        h = h[-1]
        return self.mu(h), self.logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, tokens_in: torch.Tensor):
        """Teacher-forced decode: tokens_in is the input sequence (usually SOS + chars)."""
        h0 = self.z2h(z).unsqueeze(0)
        emb = self.embed(tokens_in)
        out, _ = self.decoder(emb, h0)
        return self.out(out)

    def forward(self, tokens: torch.Tensor, lengths=None):
        # tokens: (B, T) including SOS ... EOS / PAD
        mu, logvar = self.encode(tokens, lengths)
        z = self.reparameterize(mu, logvar)
        # teacher forcing: predict tokens[:, 1:] from tokens[:, :-1]
        logits = self.decode(z, tokens[:, :-1])
        return logits, mu, logvar, z

    @torch.no_grad()
    def generate(self, z: torch.Tensor, max_len: int, sos_idx: int, eos_idx: int):
        """Autoregressive sample from a latent code, one SMILES per row of z."""
        b = z.size(0)
        h = self.z2h(z).unsqueeze(0)
        tok = torch.full((b, 1), sos_idx, dtype=torch.long, device=z.device)
        outputs = []
        finished = torch.zeros(b, dtype=torch.bool, device=z.device)
        for _ in range(max_len - 1):
            emb = self.embed(tok[:, -1:])
            out, h = self.decoder(emb, h)
            logits = self.out(out[:, -1])
            next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, eos_idx), next_tok)
            outputs.append(next_tok)
            finished = finished | (next_tok == eos_idx)
            tok = torch.cat([tok, next_tok.unsqueeze(1)], dim=1)
            if bool(finished.all()):
                break
        return torch.stack(outputs, dim=1) if outputs else tok.new_empty((b, 0))


# --------------------------------------------------------------------------- training
def _as_tensor(x, device):
    if isinstance(x, torch.Tensor):
        return x.to(device)
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def train_autoencoder(model, X, epochs: int = 20, batch_size: int = 64,
                      lr: float = 1e-3, corrupt_fn=None, loss_fn=None,
                      device=None, verbose: bool = False):
    """Train a reconstructive model. `corrupt_fn(batch)` is used for denoising / inpainting.

    Returns a list of mean training losses, one per epoch.
    """
    if device is None:
        device = get_device()
    model = model.to(device)
    X_t = _as_tensor(X, device)
    if loss_fn is None:
        loss_fn = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X_t.size(0)
    history = []
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        total, seen = 0.0, 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            clean = X_t[idx]
            inp = corrupt_fn(clean) if corrupt_fn is not None else clean
            opt.zero_grad()
            rec, *_ = model(inp)
            loss = loss_fn(rec, clean)
            loss.backward()
            opt.step()
            total += float(loss.item()) * clean.size(0)
            seen += clean.size(0)
        history.append(total / max(seen, 1))
        if verbose and (epoch + 1) % max(epochs // 5, 1) == 0:
            print(f"epoch {epoch + 1:3d}/{epochs}  loss={history[-1]:.4f}")
    return history


def vae_loss(rec, clean, mu, logvar, beta: float = 1.0, recon: str = "mse"):
    """Reconstruction + β·KL, averaged over the batch."""
    if recon == "bce":
        rec_loss = F.binary_cross_entropy(
            rec.reshape(rec.size(0), -1),
            clean.reshape(clean.size(0), -1),
            reduction="none",
        ).sum(dim=1).mean()
    else:
        rec_loss = F.mse_loss(rec, clean, reduction="none").reshape(rec.size(0), -1).sum(dim=1).mean()
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
    return rec_loss + beta * kl, rec_loss, kl


def train_vae(model, X, epochs: int = 25, batch_size: int = 64, lr: float = 1e-3,
              beta: float = 1.0, recon: str = "mse", device=None, verbose: bool = False):
    """Train a VariationalAutoencoder. Returns dict of loss curves."""
    if device is None:
        device = get_device()
    model = model.to(device)
    X_t = _as_tensor(X, device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = X_t.size(0)
    history = {"loss": [], "rec": [], "kl": []}
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n, device=device)
        tot = {"loss": 0.0, "rec": 0.0, "kl": 0.0}
        seen = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            clean = X_t[idx]
            opt.zero_grad()
            rec, mu, logvar, _ = model(clean)
            loss, rec_l, kl = vae_loss(rec, clean, mu, logvar, beta=beta, recon=recon)
            loss.backward()
            opt.step()
            b = clean.size(0)
            tot["loss"] += float(loss.item()) * b
            tot["rec"] += float(rec_l.item()) * b
            tot["kl"] += float(kl.item()) * b
            seen += b
        for k in history:
            history[k].append(tot[k] / max(seen, 1))
        if verbose and (epoch + 1) % max(epochs // 5, 1) == 0:
            print(f"epoch {epoch + 1:3d}/{epochs}  loss={history['loss'][-1]:.4f}  "
                  f"rec={history['rec'][-1]:.4f}  kl={history['kl'][-1]:.4f}")
    return history


@torch.no_grad()
def reconstruct(model, X, device=None, batch_size: int = 256):
    """Run `model` on `X` and return (reconstructions, latents) as numpy arrays."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    X_t = _as_tensor(X, device)
    recs, zs = [], []
    for start in range(0, X_t.size(0), batch_size):
        chunk = X_t[start:start + batch_size]
        out = model(chunk)
        rec, z = out[0], out[1]
        # VAE returns rec, mu, logvar, z — use mu as the latent for plots
        if len(out) == 4:
            z = out[1]  # mu
        recs.append(rec.cpu().numpy())
        zs.append(z.cpu().numpy())
    return np.concatenate(recs, 0), np.concatenate(zs, 0)


@torch.no_grad()
def reconstruction_errors(model, X, device=None, batch_size: int = 256) -> np.ndarray:
    """Per-sample mean squared reconstruction error."""
    rec, _ = reconstruct(model, X, device=device, batch_size=batch_size)
    x = np.asarray(X, dtype=np.float32)
    rec = rec.reshape(len(rec), -1)
    x = x.reshape(len(x), -1)
    return ((rec - x) ** 2).mean(axis=1)


# --------------------------------------------------------------------------- plotting (runtime, used when the user runs the notebooks)
def plot_loss_curve(history, title: str = "Training loss", ax=None):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(5.6, 3.2))
    y = history["loss"] if isinstance(history, dict) else history
    ax.plot(np.arange(1, len(y) + 1), y, color=COLORS["encoder"], lw=2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title(title)
    if created:
        return ax.figure, ax
    return ax


def show_image_row(images, titles=None, cmap="gray_r", vmin=0, vmax=1, figsize=None):
    """A single row of greyscale images. `images` is a list or (N, H, W) array."""
    imgs = list(images) if not hasattr(images, "reshape") or getattr(images, "ndim", 1) == 1 else list(images)
    if isinstance(images, np.ndarray) and images.ndim == 3:
        imgs = [images[i] for i in range(len(images))]
    n = len(imgs)
    if figsize is None:
        figsize = (1.6 * n + 0.4, 2.0)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        ax.imshow(imgs[i], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.axis("off")
        if titles is not None:
            ax.set_title(titles[i], fontsize=10)
    fig.tight_layout()
    return fig, axes


def show_reconstructions(original, recon, n: int = 8, title_orig: str = "original",
                         title_rec: str = "reconstruction", cmap="gray_r"):
    """Two rows: originals on top, reconstructions below."""
    n = min(n, len(original), len(recon))
    fig, axes = plt.subplots(2, n, figsize=(1.5 * n + 0.6, 3.4))
    if n == 1:
        axes = np.array(axes).reshape(2, 1)
    for i in range(n):
        axes[0, i].imshow(original[i], cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        axes[1, i].imshow(recon[i], cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        axes[0, i].axis("off")
        axes[1, i].axis("off")
        if i == 0:
            axes[0, i].set_ylabel(title_orig, fontsize=10)
            axes[1, i].set_ylabel(title_rec, fontsize=10)
    fig.tight_layout()
    return fig, axes


def plot_signals(rows, labels=None, title: str = None, figsize=None):
    """Overlay or stack 1-D signals. `rows` is a list of (signal, style_dict) or just arrays."""
    series = []
    for r in rows:
        if isinstance(r, tuple) or isinstance(r, list):
            series.append(r)
        else:
            series.append((r, {}))
    n = len(series)
    if figsize is None:
        figsize = (7.5, 1.6 * n + 0.4)
    fig, axes = plt.subplots(n, 1, figsize=figsize, sharex=True)
    if n == 1:
        axes = [axes]
    default_colors = [COLORS["ok"], COLORS["noise"], COLORS["encoder"], COLORS["bottleneck"]]
    for i, ax in enumerate(axes):
        sig, style = series[i]
        color = style.get("color", default_colors[i % len(default_colors)])
        ax.plot(sig, color=color, lw=style.get("lw", 1.4))
        ax.set_ylabel(labels[i] if labels is not None else "", fontsize=10)
        ax.set_yticks([])
    axes[-1].set_xlabel("time (samples)")
    if title:
        axes[0].set_title(title)
    fig.tight_layout()
    return fig, axes


def plot_latent_2d(z, y, title: str = "Latent space", ax=None, legend: bool = True):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(5.2, 4.4))
    y = np.asarray(y)
    classes = np.unique(y)
    cmap = plt.colormaps["tab10"]
    for i, c in enumerate(classes):
        m = y == c
        ax.scatter(z[m, 0], z[m, 1], s=18, alpha=0.85, color=cmap(i % 10),
                   label=str(c), edgecolors="none")
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="datalim")
    if legend and len(classes) <= 12:
        ax.legend(frameon=False, fontsize=8, markerscale=1.2, loc="best")
    if created:
        return ax.figure, ax
    return ax


def plot_latent_3d(z, y, title: str = "3-D latent space", interactive: bool = True):
    """Interactive Plotly scatter if available, otherwise a matplotlib 3-D view.

    Returns a Plotly figure *or* a (matplotlib figure, ax) tuple.
    """
    y = np.asarray(y).astype(str)
    if interactive:
        try:
            import plotly.express as px
            import pandas as pd
            df = pd.DataFrame({"z1": z[:, 0], "z2": z[:, 1], "z3": z[:, 2], "label": y})
            fig = px.scatter_3d(df, x="z1", y="z2", z="z3", color="label", title=title,
                                width=640, height=520)
            fig.update_traces(marker=dict(size=3))
            fig.update_layout(legend=dict(itemsizing="constant"))
            return fig
        except Exception:
            pass
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(6.0, 5.0))
    ax = fig.add_subplot(111, projection="3d")
    classes = np.unique(y)
    cmap = plt.colormaps["tab10"]
    for i, c in enumerate(classes):
        m = y == c
        ax.scatter(z[m, 0], z[m, 1], z[m, 2], s=16, color=cmap(i % 10), label=str(c), alpha=0.85)
    ax.set_xlabel("$z_1$")
    ax.set_ylabel("$z_2$")
    ax.set_zlabel("$z_3$")
    ax.set_title(title)
    if len(classes) <= 12:
        ax.legend(frameon=False, fontsize=8, loc="best")
    return fig, ax


def plot_error_histogram(errors_normal, errors_anomaly=None,
                         title: str = "Reconstruction error", threshold=None, ax=None):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.hist(errors_normal, bins=30, color=COLORS["ok"], alpha=0.75, label="normal", density=True)
    if errors_anomaly is not None:
        ax.hist(errors_anomaly, bins=30, color=COLORS["anomaly"], alpha=0.7,
                label="anomaly", density=True)
    if threshold is not None:
        ax.axvline(threshold, color=COLORS["box"], ls="--", lw=1.2, label=f"threshold = {threshold:.3f}")
    ax.set_xlabel("mean squared reconstruction error")
    ax.set_ylabel("density")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=9)
    if created:
        return ax.figure, ax
    return ax


@torch.no_grad()
def vae_latent_grid(model, x_range=(-2.5, 2.5), y_range=(-2.5, 2.5), steps: int = 10,
                    img_shape=(8, 8), device=None):
    """Decode a grid of 2-D latent points into a single mosaic image."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    xs = np.linspace(*x_range, steps)
    ys = np.linspace(*y_range, steps)
    h, w = img_shape
    canvas = np.zeros((steps * h, steps * w), dtype=np.float32)
    for i, yv in enumerate(ys[::-1]):  # y up
        for j, xv in enumerate(xs):
            z = torch.tensor([[xv, yv]], dtype=torch.float32, device=device)
            rec = model.decode(z).cpu().numpy().reshape(h, w)
            canvas[i * h:(i + 1) * h, j * w:(j + 1) * w] = rec
    return canvas


@torch.no_grad()
def interpolate_latents(model, z_a, z_b, steps: int = 8, img_shape=(8, 8), device=None):
    """Linear interpolation between two latent codes, decoded as images."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    z_a = torch.as_tensor(z_a, dtype=torch.float32, device=device).reshape(1, -1)
    z_b = torch.as_tensor(z_b, dtype=torch.float32, device=device).reshape(1, -1)
    alphas = np.linspace(0, 1, steps)
    recs = []
    for a in alphas:
        z = (1 - a) * z_a + a * z_b
        rec = model.decode(z).cpu().numpy().reshape(img_shape)
        recs.append(rec)
    return np.stack(recs, 0)


# --------------------------------------------------------------------------- conceptual diagrams
def _box(ax, x, y, w, h, facecolor, edgecolor, text, fontsize=10, lw=1.4,
         radius=0.12, text_color=None, va="center"):
    from matplotlib.patches import FancyBboxPatch

    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=lw, edgecolor=edgecolor, facecolor=facecolor, zorder=2,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text, ha="center", va=va,
        fontsize=fontsize, color=text_color or COLORS["text"],
        zorder=3, linespacing=1.3,
    )
    return p


def _arrow(ax, x1, y1, x2, y2, color=None):
    from matplotlib.patches import FancyArrowPatch

    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
            linewidth=1.4, color=color or COLORS["box"], zorder=1,
        )
    )


def draw_autoencoder_architecture(ax=None, title="An autoencoder"):
    """Encoder → bottleneck → decoder, with a reconstructed output."""
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.2, 3.6))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0.2, 3.5)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    mid = 1.55
    _box(ax, 0.25, 1.05, 1.8, 1.15, "#FFFFFF", COLORS["box"], "input\n$x$", 11)
    _arrow(ax, 2.1, mid, 2.5, mid)
    _box(ax, 2.55, 0.85, 2.4, 1.55, COLORS["encoder_fill"], COLORS["encoder"],
         "encoder\n$f(\\cdot)$", 11, lw=1.6)
    _arrow(ax, 5.0, mid, 5.4, mid)
    _box(ax, 5.45, 1.0, 1.7, 1.25, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "bottleneck\n$z$", 11, lw=1.8)
    _arrow(ax, 7.2, mid, 7.6, mid)
    _box(ax, 7.65, 0.85, 2.4, 1.55, COLORS["decoder_fill"], COLORS["decoder"],
         "decoder\n$g(\\cdot)$", 11, lw=1.6)
    _arrow(ax, 10.1, mid, 10.5, mid)
    _box(ax, 10.55, 1.05, 1.6, 1.15, "#FFFFFF", COLORS["box"],
         "output\n$\\hat{x}$", 11)
    ax.text(6.3, 0.4, "$z = f(x)$   ·   $\\hat{x} = g(z)$   ·   train so that $\\hat{x} \\approx x$",
            ha="center", fontsize=9.5, color=COLORS["muted"], fontstyle="italic")
    if created:
        return ax.figure, ax
    return ax


def draw_bottleneck_idea(ax=None, title="Why a narrow bottleneck helps"):
    """A wide hidden layer can copy; a narrow one must compress."""
    created = ax is None
    if created:
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.8))
    else:
        # if a single ax is passed, just draw the narrow one
        axes = [ax]
        fig = ax.figure

    def funnel(ax, widths, labels, colors, title_):
        ax.set_xlim(0, 6.2)
        ax.set_ylim(0.15, 4.6)
        ax.set_axis_off()
        ax.set_title(title_, fontsize=11, color=COLORS["text"])
        # widths are relative bar heights; place 4 layers
        xs = [0.4, 1.8, 3.2, 4.6]
        cy = 2.35
        for x, w, lab, col in zip(xs, widths, labels, colors):
            h = 0.45 + 2.6 * w
            y = cy - h / 2
            fill, edge = col
            _box(ax, x, y, 1.15, h, fill, edge, lab, fontsize=8.5, lw=1.5)
            if x != xs[-1]:
                _arrow(ax, x + 1.15, cy, x + 1.35, cy)

    wide = [(COLORS["encoder_fill"], COLORS["encoder"]),
            (COLORS["encoder_fill"], COLORS["encoder"]),
            (COLORS["decoder_fill"], COLORS["decoder"]),
            ("#FFFFFF", COLORS["box"])]
    funnel(axes[0], [1.0, 0.95, 0.95, 1.0],
           ["$x$\n64", "hidden\n64", "hidden\n64", "$\\hat{x}$\n64"],
           [("#FFFFFF", COLORS["box"])] + wide[1:],
           "No bottleneck — the net can copy")
    funnel(axes[1], [1.0, 0.28, 0.28, 1.0],
           ["$x$\n64", "bottleneck\n2", "decoder", "$\\hat{x}$\n64"],
           [("#FFFFFF", COLORS["box"]),
            (COLORS["bottleneck_fill"], COLORS["bottleneck"]),
            (COLORS["decoder_fill"], COLORS["decoder"]),
            ("#FFFFFF", COLORS["box"])],
           "A tight bottleneck — the net must compress")
    if created:
        fig.tight_layout()
        return fig, axes
    return ax


def draw_denoising_idea(ax=None, title="A denoising autoencoder"):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.2, 3.4))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0.15, 3.4)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    mid = 1.7
    _box(ax, 0.2, 1.15, 1.55, 1.15, "#FFFFFF", COLORS["box"], "clean\n$x$", 10)
    _arrow(ax, 1.8, mid, 2.15, mid)
    _box(ax, 2.2, 1.15, 1.85, 1.15, COLORS["noise_fill"], COLORS["noise"],
         "add noise\n$\\tilde{x}$", 10, lw=1.6)
    _arrow(ax, 4.1, mid, 4.45, mid)
    _box(ax, 4.5, 0.95, 2.2, 1.55, COLORS["encoder_fill"], COLORS["encoder"],
         "autoencoder", 11, lw=1.6)
    _arrow(ax, 6.75, mid, 7.1, mid)
    _box(ax, 7.15, 1.15, 1.7, 1.15, COLORS["decoder_fill"], COLORS["decoder"],
         "output\n$\\hat{x}$", 10)
    _arrow(ax, 8.9, mid, 9.25, mid)
    _box(ax, 9.3, 1.15, 2.8, 1.15, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "loss:  $\\|\\hat{x} - x\\|^2$\n(compare to the *clean* $x$)", 9, lw=1.6)
    if created:
        return ax.figure, ax
    return ax


def draw_inpainting_idea(ax=None, title="Inpainting: fill in the missing part"):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.2, 3.4))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0.15, 3.4)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    mid = 1.7
    _box(ax, 0.2, 1.15, 1.7, 1.15, "#FFFFFF", COLORS["box"], "complete\n$x$", 10)
    _arrow(ax, 1.95, mid, 2.3, mid)
    _box(ax, 2.35, 1.15, 2.15, 1.15, COLORS["noise_fill"], COLORS["noise"],
         "mask a patch\n$x \\odot m$", 10, lw=1.6)
    _arrow(ax, 4.55, mid, 4.9, mid)
    _box(ax, 4.95, 0.95, 2.2, 1.55, COLORS["encoder_fill"], COLORS["encoder"],
         "autoencoder", 11, lw=1.6)
    _arrow(ax, 7.2, mid, 7.55, mid)
    _box(ax, 7.6, 1.15, 1.8, 1.15, COLORS["decoder_fill"], COLORS["decoder"],
         "filled in\n$\\hat{x}$", 10)
    _arrow(ax, 9.45, mid, 9.8, mid)
    _box(ax, 9.85, 1.15, 2.3, 1.15, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "loss against\nthe complete $x$", 10, lw=1.6)
    if created:
        return ax.figure, ax
    return ax


def draw_unet_vs_ae(ax=None, title="A plain autoencoder vs. a U-Net"):
    created = ax is None
    if created:
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    else:
        fig, axes = ax.figure, [ax]

    # left: plain AE, information must pass the bottleneck
    ax = axes[0]
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0.1, 4.6)
    ax.set_axis_off()
    ax.set_title("Plain autoencoder", fontsize=12, color=COLORS["text"])
    _box(ax, 0.3, 3.35, 1.6, 0.8, "#FFFFFF", COLORS["box"], "input", 10)
    _box(ax, 0.3, 2.25, 1.6, 0.8, COLORS["encoder_fill"], COLORS["encoder"], "down 1", 10)
    _box(ax, 0.3, 1.15, 1.6, 0.8, COLORS["encoder_fill"], COLORS["encoder"], "down 2", 10)
    _box(ax, 2.4, 1.15, 1.6, 0.8, COLORS["bottleneck_fill"], COLORS["bottleneck"], "bottleneck", 9)
    _box(ax, 4.5, 1.15, 1.6, 0.8, COLORS["decoder_fill"], COLORS["decoder"], "up 2", 10)
    _box(ax, 4.5, 2.25, 1.6, 0.8, COLORS["decoder_fill"], COLORS["decoder"], "up 1", 10)
    _box(ax, 4.5, 3.35, 1.6, 0.8, "#FFFFFF", COLORS["box"], "output", 10)
    for y1, y2 in ((3.75, 2.65), (2.65, 1.55)):
        _arrow(ax, 1.1, y1 - 0.4, 1.1, y2 + 0.4)
    _arrow(ax, 1.95, 1.55, 2.35, 1.55)
    _arrow(ax, 4.05, 1.55, 4.45, 1.55)
    _arrow(ax, 5.3, 2.0, 5.3, 2.25)
    _arrow(ax, 5.3, 3.1, 5.3, 3.35)
    ax.text(3.2, 0.4, "fine detail must squeeze\nthrough the bottleneck",
            ha="center", fontsize=8.5, color=COLORS["muted"], fontstyle="italic")

    # right: U-Net with skips
    ax = axes[1]
    ax.set_xlim(0, 6.4)
    ax.set_ylim(0.1, 4.6)
    ax.set_axis_off()
    ax.set_title("U-Net (skip connections)", fontsize=12, color=COLORS["text"])
    _box(ax, 0.3, 3.35, 1.6, 0.8, "#FFFFFF", COLORS["box"], "input", 10)
    _box(ax, 0.3, 2.25, 1.6, 0.8, COLORS["encoder_fill"], COLORS["encoder"], "down 1", 10)
    _box(ax, 0.3, 1.15, 1.6, 0.8, COLORS["encoder_fill"], COLORS["encoder"], "down 2", 10)
    _box(ax, 2.4, 1.15, 1.6, 0.8, COLORS["bottleneck_fill"], COLORS["bottleneck"], "bottleneck", 9)
    _box(ax, 4.5, 1.15, 1.6, 0.8, COLORS["decoder_fill"], COLORS["decoder"], "up 2", 10)
    _box(ax, 4.5, 2.25, 1.6, 0.8, COLORS["decoder_fill"], COLORS["decoder"], "up 1", 10)
    _box(ax, 4.5, 3.35, 1.6, 0.8, "#FFFFFF", COLORS["box"], "output", 10)
    for y1, y2 in ((3.75, 2.65), (2.65, 1.55)):
        _arrow(ax, 1.1, y1 - 0.4, 1.1, y2 + 0.4)
    _arrow(ax, 1.95, 1.55, 2.35, 1.55)
    _arrow(ax, 4.05, 1.55, 4.45, 1.55)
    _arrow(ax, 5.3, 2.0, 5.3, 2.25)
    _arrow(ax, 5.3, 3.1, 5.3, 3.35)
    # skip arrows: down1 → up1 and down2 → up2
    ax.annotate("", xy=(4.5, 2.65), xytext=(1.9, 2.65),
                arrowprops=dict(arrowstyle="-|>", color=COLORS["skip"], lw=1.8))
    ax.annotate("", xy=(4.5, 1.55), xytext=(1.9, 1.55),
                arrowprops=dict(arrowstyle="-|>", color=COLORS["skip"], lw=1.8,
                                connectionstyle="arc3,rad=-0.22"))
    ax.text(3.2, 2.85, "skip", ha="center", fontsize=8, color=COLORS["skip"], fontstyle="italic")
    ax.text(3.2, 1.22, "skip", ha="center", fontsize=8, color=COLORS["skip"], fontstyle="italic")
    ax.text(3.2, 0.4, "fine detail takes a shortcut\naround the bottleneck",
            ha="center", fontsize=8.5, color=COLORS["muted"], fontstyle="italic")
    if created:
        fig.tight_layout()
        return fig, axes
    return axes


def draw_vae_idea(ax=None, title="A variational autoencoder samples from a distribution"):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.4, 3.8))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0.15, 3.7)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    mid = 1.85
    _box(ax, 0.2, 1.2, 1.5, 1.2, "#FFFFFF", COLORS["box"], "input\n$x$", 10)
    _arrow(ax, 1.75, mid, 2.1, mid)
    _box(ax, 2.15, 0.85, 2.35, 1.9, COLORS["encoder_fill"], COLORS["encoder"],
         "encoder\n$\\mu(x),\\,\\sigma(x)$", 10, lw=1.6)
    _arrow(ax, 4.55, mid, 4.9, mid)
    _box(ax, 4.95, 0.85, 2.5, 1.9, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "sample\n$z = \\mu + \\sigma \\odot \\varepsilon$\n$\\varepsilon \\sim \\mathcal{N}(0,I)$",
         9, lw=1.8)
    _arrow(ax, 7.5, mid, 7.85, mid)
    _box(ax, 7.9, 0.85, 2.2, 1.9, COLORS["decoder_fill"], COLORS["decoder"],
         "decoder\n$g(z)$", 10, lw=1.6)
    _arrow(ax, 10.15, mid, 10.5, mid)
    _box(ax, 10.55, 1.2, 1.8, 1.2, "#FFFFFF", COLORS["box"], "output\n$\\hat{x}$", 10)
    if created:
        return ax.figure, ax
    return ax


def draw_reparameterization(ax=None, title="The reparameterization trick"):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(10.8, 3.6))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0.2, 3.6)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    # left: sampling blocks gradients
    _box(ax, 0.25, 2.15, 2.2, 1.05, COLORS["noise_fill"], COLORS["noise"],
         "draw $z \\sim q_\\phi(z\\mid x)$\ndirectly", 9)
    _box(ax, 0.25, 0.45, 2.2, 1.05, "#F3E0E0", COLORS["anomaly"],
         "gradient cannot\ncross a random draw", 9)
    ax.text(1.35, 3.35, "Blocked path", ha="center", fontsize=10, color=COLORS["anomaly"])
    # right: reparam
    _box(ax, 4.2, 2.35, 1.7, 0.85, COLORS["encoder_fill"], COLORS["encoder"], "$\\mu, \\sigma$", 10)
    _box(ax, 6.3, 2.35, 1.7, 0.85, COLORS["noise_fill"], COLORS["noise"],
         "$\\varepsilon \\sim \\mathcal{N}(0,I)$", 9)
    _box(ax, 5.25, 0.85, 2.7, 1.1, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "$z = \\mu + \\sigma \\odot \\varepsilon$", 11, lw=1.8)
    _arrow(ax, 5.05, 2.35, 6.15, 1.95)
    _arrow(ax, 7.15, 2.35, 7.0, 1.95)
    _box(ax, 8.5, 0.85, 2.5, 1.1, COLORS["decoder_fill"], COLORS["decoder"],
         "gradients flow\nthrough $\\mu$ and $\\sigma$", 9)
    _arrow(ax, 7.95, 1.4, 8.45, 1.4)
    ax.text(6.6, 3.35, "Reparameterized path", ha="center", fontsize=10, color=COLORS["decoder"])
    if created:
        return ax.figure, ax
    return ax


def draw_anomaly_idea(ax=None, title="Anomaly detection by reconstruction error"):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(10.8, 3.6))
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0.15, 3.5)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    _box(ax, 0.25, 1.9, 3.3, 1.2, COLORS["encoder_fill"], COLORS["encoder"],
         "train only on\n“normal” examples", 10, lw=1.6)
    _box(ax, 0.25, 0.4, 3.3, 1.2, "#FFFFFF", COLORS["box"],
         "at test time, score\n$e = \\|x - \\hat{x}\\|^2$", 10)
    _arrow(ax, 3.65, 2.0, 4.2, 2.0)
    _box(ax, 4.3, 1.9, 2.8, 1.2, COLORS["ok"], "#1B7A6E",
         "low error\n→ probably normal", 10, lw=1.6, text_color="white")
    _box(ax, 4.3, 0.4, 2.8, 1.2, COLORS["anomaly"], "#7A1B1B",
         "high error\n→ unusual / unseen", 10, lw=1.6, text_color="white")
    _arrow(ax, 7.2, 2.5, 7.7, 2.5)
    _arrow(ax, 7.2, 1.0, 7.7, 1.0)
    _box(ax, 7.8, 0.7, 3.5, 2.3, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "The model has only ever\npractised reconstructing\nnormal data, so a new kind\nof input is hard to copy.",
         10, lw=1.6)
    if created:
        return ax.figure, ax
    return ax


def draw_powers_overview(ax=None, title="What an autoencoder can do"):
    """A compact menu of the course topics."""
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.2, 4.6))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0.15, 5.0)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=6, color=COLORS["text"])
    items = [
        (0.2, 3.4, COLORS["encoder_fill"], COLORS["encoder"], "Reconstruct\nand compress"),
        (3.1, 3.4, COLORS["noise_fill"], COLORS["noise"], "Denoise signals\nand images"),
        (6.0, 3.4, COLORS["noise_fill"], COLORS["noise"], "Inpaint\nmissing parts"),
        (8.9, 3.4, COLORS["skip_fill"], COLORS["skip"], "U-Net: keep\nfine detail"),
        (0.2, 1.7, COLORS["bottleneck_fill"], COLORS["bottleneck"], "Plot and cluster\nin latent space"),
        (3.1, 1.7, "#F3E0E0", COLORS["anomaly"], "Detect\nanomalies"),
        (6.0, 1.7, COLORS["decoder_fill"], COLORS["decoder"], "Generate\nand interpolate"),
        (8.9, 1.7, COLORS["encoder_fill"], COLORS["encoder"], "Apply the same\nideas to molecules"),
    ]
    for x, y, fill, edge, text in items:
        _box(ax, x, y, 2.7, 1.35, fill, edge, text, 10, lw=1.5)
    ax.text(6.0, 0.55, "Each box is one (or two) notebooks in this course.",
            ha="center", fontsize=9.5, color=COLORS["muted"], fontstyle="italic")
    if created:
        return ax.figure, ax
    return ax


def draw_fingerprint_ae(ax=None, title="A fingerprint autoencoder"):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.2, 3.5))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0.2, 3.4)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    mid = 1.65
    _box(ax, 0.2, 1.05, 2.15, 1.25, "#FFFFFF", COLORS["box"],
         "molecule\nSMILES → Morgan bits", 9)
    _arrow(ax, 2.4, mid, 2.75, mid)
    _box(ax, 2.8, 0.9, 2.2, 1.55, COLORS["encoder_fill"], COLORS["encoder"],
         "encoder\n1024 → $z$", 10, lw=1.6)
    _arrow(ax, 5.05, mid, 5.4, mid)
    _box(ax, 5.45, 1.05, 1.6, 1.25, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "latent\n$z$ (2 or 8)", 10, lw=1.8)
    _arrow(ax, 7.1, mid, 7.45, mid)
    _box(ax, 7.5, 0.9, 2.2, 1.55, COLORS["decoder_fill"], COLORS["decoder"],
         "decoder\n$z$ → 1024", 10, lw=1.6)
    _arrow(ax, 9.75, mid, 10.1, mid)
    _box(ax, 10.15, 1.05, 2.0, 1.25, "#FFFFFF", COLORS["box"],
         "reconstructed\nfingerprint", 9)
    if created:
        return ax.figure, ax
    return ax


def draw_smiles_vae(ax=None, title="A character-level SMILES VAE"):
    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(11.2, 3.6))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0.2, 3.5)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=13, pad=8, color=COLORS["text"])
    mid = 1.7
    _box(ax, 0.2, 1.1, 2.0, 1.25, "#FFFFFF", COLORS["box"],
         "SMILES string\nCCOC(=O)...", 9)
    _arrow(ax, 2.25, mid, 2.6, mid)
    _box(ax, 2.65, 0.9, 2.25, 1.65, COLORS["encoder_fill"], COLORS["encoder"],
         "GRU encoder\n$\\mu, \\sigma$", 10, lw=1.6)
    _arrow(ax, 4.95, mid, 5.3, mid)
    _box(ax, 5.35, 0.9, 1.8, 1.65, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "sample $z$", 10, lw=1.8)
    _arrow(ax, 7.2, mid, 7.55, mid)
    _box(ax, 7.6, 0.9, 2.25, 1.65, COLORS["decoder_fill"], COLORS["decoder"],
         "GRU decoder\ncharacter by character", 9, lw=1.6)
    _arrow(ax, 9.9, mid, 10.25, mid)
    _box(ax, 10.3, 1.1, 1.9, 1.25, "#FFFFFF", COLORS["box"],
         "new SMILES\n(check with RDKit)", 9)
    if created:
        return ax.figure, ax
    return ax


def draw_sparse_contractive(ax=None, title="Two classical regularisers"):
    created = ax is None
    if created:
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.6))
    else:
        fig, axes = ax.figure, [ax]
    axes[0].set_xlim(0, 6.0)
    axes[0].set_ylim(0.2, 3.6)
    axes[0].set_axis_off()
    axes[0].set_title("Sparse autoencoder", fontsize=12, color=COLORS["text"])
    _box(axes[0], 0.3, 1.1, 2.2, 1.4, COLORS["encoder_fill"], COLORS["encoder"],
         "hidden units\nmostly off", 10, lw=1.6)
    _box(axes[0], 3.3, 1.1, 2.4, 1.4, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "add $\\lambda\\|h\\|_1$\nto the loss", 10, lw=1.6)
    _arrow(axes[0], 2.55, 1.8, 3.25, 1.8)
    axes[0].text(3.0, 0.45, "An over-complete hidden layer still\nlearns structure, because of sparsity.",
                 ha="center", fontsize=8.5, color=COLORS["muted"], fontstyle="italic")

    axes[1].set_xlim(0, 6.0)
    axes[1].set_ylim(0.2, 3.6)
    axes[1].set_axis_off()
    axes[1].set_title("Contractive autoencoder", fontsize=12, color=COLORS["text"])
    _box(axes[1], 0.3, 1.1, 2.2, 1.4, COLORS["encoder_fill"], COLORS["encoder"],
         "encoder Jacobian\n$J_f(x)$", 10, lw=1.6)
    _box(axes[1], 3.3, 1.1, 2.4, 1.4, COLORS["bottleneck_fill"], COLORS["bottleneck"],
         "add $\\lambda\\|J_f\\|_F^2$\nto the loss", 10, lw=1.6)
    _arrow(axes[1], 2.55, 1.8, 3.25, 1.8)
    axes[1].text(3.0, 0.45, "Nearby inputs should map to nearby\ncodes — the encoder is locally flat.",
                 ha="center", fontsize=8.5, color=COLORS["muted"], fontstyle="italic")
    if created:
        fig.tight_layout()
        return fig, axes
    return axes


def render_course_figures(docs_dir: str | None = None) -> list[str]:
    """Draw every conceptual diagram into docs/figures/ and return the paths."""
    if docs_dir is not None:
        set_docs_dir(docs_dir)
    set_plot_style()
    jobs = [
        ("01_architecture.png", draw_autoencoder_architecture),
        ("01_bottleneck.png", draw_bottleneck_idea),
        ("01_powers.png", draw_powers_overview),
        ("03_denoising.png", draw_denoising_idea),
        ("05_inpainting.png", draw_inpainting_idea),
        ("06_unet_vs_ae.png", draw_unet_vs_ae),
        ("09_anomaly.png", draw_anomaly_idea),
        ("10_vae.png", draw_vae_idea),
        ("10_reparameterization.png", draw_reparameterization),
        ("11_variants.png", draw_sparse_contractive),
        ("12_fingerprint_ae.png", draw_fingerprint_ae),
        ("15_smiles_vae.png", draw_smiles_vae),
    ]
    paths = []
    for name, fn in jobs:
        out = fn()
        fig = out[0]
        path = save_fig(fig, name)
        plt.close(fig)
        paths.append(path)
    return paths

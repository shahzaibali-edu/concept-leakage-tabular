"""Concept bottleneck models (Koh et al., 2020) for tabular data, in PyTorch.

    x --encoder--> concept logits --sigmoid--> c_hat (probabilities) --head--> y

The head sees only c_hat. If c_hat carries information about y beyond the true
concepts, that is leakage; concept_leakage.estimator measures it.

Training modes
--------------
joint        encoder and head trained together on
             task loss + lambda * sum_j BCE(c_hat_j, c_j)
             (concept losses summed over concepts, as in the authors' code).
             Small lambda: the task loss dominates and c_hat is free to carry
             extra information (more leakage expected). Large lambda: c_hat is
             pushed towards the true concepts (less leakage expected).
independent  encoder trained on the concept loss only; head trained on the TRUE
             concepts. c_hat never receives task gradients, so it is the
             low-leakage reference. (A "sequential" CBM, whose head is
             trained on c_hat instead, has the same encoder and therefore the
             same c_hat and the same leakage, so it is not a separate case
             for leakage measurement.)

Location encoding
-----------------
The concept check (E0) showed that road concepts are predicted mostly from
location. A plain network struggles to learn fine spatial patterns from raw
latitude/longitude, so the encoder also receives random Fourier features
sin(2 pi B loc), cos(2 pi B loc) at several spatial scales (Tancik et al., 2020).

Rules
-----
No class weights anywhere: the leakage measure is built on probabilities, and
class weights distort them. Early stopping uses the CBM's own validation rows.
"""

from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

__all__ = ["CBMConfig", "FourierFeatures", "ConceptBottleneckModel", "train_cbm",
           "predict_concepts", "predict_task_proba"]


@dataclass(frozen=True)
class CBMConfig:
    """Everything that defines how a CBM is built and trained.

    Attributes:
        mode: "joint" or "independent" (see module docstring).
        concept_weight: lambda, the weight of the summed concept loss (joint only).
        hidden: hidden layer sizes of the concept encoder.
        head_hidden: hidden units of the task head (0 = linear head).
        fourier_per_scale: random Fourier frequencies per spatial scale (0 = off).
        fourier_scales: frequency scales, in standardised latitude/longitude units.
        dropout: dropout in the encoder.
        lr, weight_decay: Adam settings.
        batch_size, max_epochs, patience: training loop; patience is the number
            of epochs without validation improvement before stopping.
        seed: controls weight initialisation, Fourier frequencies and batch order.
        threads: CPU threads for PyTorch (None = PyTorch default).
        device: "auto" (GPU if available), "cpu" or "cuda".
    """

    mode: str = "joint"
    concept_weight: float = 1.0
    hidden: tuple[int, ...] = (256, 256)
    head_hidden: int = 32
    fourier_per_scale: int = 32
    fourier_scales: tuple[float, ...] = (1.0, 4.0, 16.0, 64.0)
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 1024
    max_epochs: int = 30
    patience: int = 4
    seed: int = 0
    threads: int | None = None
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.mode not in ("joint", "independent"):
            raise ValueError("mode must be 'joint' or 'independent'.")
        if self.concept_weight < 0:
            raise ValueError("concept_weight must be >= 0.")

    def to_dict(self) -> dict:
        return {f"cbm_{k}": (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}


class FourierFeatures(nn.Module):
    """Random Fourier features of the location columns at several spatial scales."""

    def __init__(self, in_dim: int, n_per_scale: int, scales: tuple[float, ...], seed: int):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        b = torch.cat([torch.randn(n_per_scale, in_dim, generator=g) * s for s in scales])
        self.register_buffer("B", b)

    @property
    def out_dim(self) -> int:
        return 2 * self.B.shape[0]

    def forward(self, loc: torch.Tensor) -> torch.Tensor:
        proj = 2 * math.pi * loc @ self.B.T
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=1)


def _mlp(sizes: list[int], dropout: float = 0.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class ConceptBottleneckModel(nn.Module):
    """Encoder x -> concept logits, head c_hat -> task logits."""

    def __init__(self, n_inputs: int, location_idx: list[int], n_concepts: int, n_classes: int,
                 cfg: CBMConfig):
        super().__init__()
        self.location_idx = list(location_idx)
        self.fourier = None
        enc_in = n_inputs
        if cfg.fourier_per_scale > 0 and self.location_idx:
            self.fourier = FourierFeatures(len(self.location_idx), cfg.fourier_per_scale,
                                           tuple(cfg.fourier_scales), cfg.seed)
            enc_in += self.fourier.out_dim
        self.encoder = _mlp([enc_in, *cfg.hidden, n_concepts], cfg.dropout)
        out = 1 if n_classes == 2 else n_classes
        head_sizes = [n_concepts, cfg.head_hidden, out] if cfg.head_hidden > 0 else [n_concepts, out]
        self.head = _mlp(head_sizes)
        self.n_classes = n_classes

    def concept_logits(self, x: torch.Tensor) -> torch.Tensor:
        if self.fourier is not None:
            x = torch.cat([x, self.fourier(x[:, self.location_idx])], dim=1)
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits_c = self.concept_logits(x)
        return logits_c, self.head(torch.sigmoid(logits_c))


def train_cbm(
    X: np.ndarray, C: np.ndarray, y: np.ndarray,
    train_idx: np.ndarray, val_idx: np.ndarray,
    location_idx: list[int], n_classes: int, cfg: CBMConfig,
) -> tuple[ConceptBottleneckModel, dict]:
    """Train a CBM and return it (best validation weights) with a training history."""
    torch.manual_seed(cfg.seed)
    if cfg.threads is not None:
        torch.set_num_threads(cfg.threads)
    device = _device(cfg.device)
    model = ConceptBottleneckModel(X.shape[1], location_idx, C.shape[1], n_classes, cfg).to(device)
    data = _tensors(X, C, y, device)

    if cfg.mode == "joint":
        params = model.parameters()

        def joint_loss(m, xb, cb, yb):
            logits_c, logits_y = m(xb)
            return _task_loss(m, logits_y, yb) + cfg.concept_weight * _concept_loss(logits_c, cb)

        hist = _fit(model, params, data, train_idx, val_idx, cfg, device, loss_fn=joint_loss)
        return model, {"joint": hist}

    # independent: (1) encoder on concepts only, (2) head on the true concepts.
    hist_enc = _fit(model, model.encoder.parameters(), data, train_idx, val_idx, cfg, device,
                    loss_fn=lambda m, xb, cb, yb: _concept_loss(m.concept_logits(xb), cb))
    hist_head = _fit(model, model.head.parameters(), data, train_idx, val_idx, cfg, device,
                     loss_fn=lambda m, xb, cb, yb: _task_loss(m, m.head(cb), yb))
    return model, {"encoder": hist_enc, "head": hist_head}


@torch.no_grad()
def predict_concepts(model: ConceptBottleneckModel, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Concept probabilities c_hat for every row of X."""
    model.eval()
    device = next(model.parameters()).device
    out = [torch.sigmoid(model.concept_logits(_rows(X, i, batch_size, device))).cpu()
           for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy().astype(np.float64)


@torch.no_grad()
def predict_task_proba(model: ConceptBottleneckModel, X: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    """Task class probabilities, shape (n, J), predicted from c_hat."""
    model.eval()
    device = next(model.parameters()).device
    outs = []
    for i in range(0, len(X), batch_size):
        logits = model(_rows(X, i, batch_size, device))[1].double()   # float64: rows sum to 1 exactly
        if model.n_classes == 2:
            p1 = torch.sigmoid(logits[:, 0])
            outs.append(torch.stack([1 - p1, p1], dim=1).cpu())
        else:
            outs.append(torch.softmax(logits, dim=1).cpu())
    return torch.cat(outs).numpy()


# --------------------------------------------------------------------------
# Internals
# --------------------------------------------------------------------------

def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _rows(X, start, size, device) -> torch.Tensor:
    return torch.tensor(np.asarray(X[start:start + size]), dtype=torch.float32, device=device)


def _tensors(X, C, y, device):
    # torch.tensor copies, so read-only NumPy arrays (e.g. from pandas) are fine.
    return (torch.tensor(np.asarray(X), dtype=torch.float32, device=device),
            torch.tensor(np.asarray(C), dtype=torch.float32, device=device),
            torch.tensor(np.asarray(y), dtype=torch.long, device=device))


def _concept_loss(logits_c: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Sum over concepts of the mean binary cross-entropy (as in the authors' code)."""
    return nn.functional.binary_cross_entropy_with_logits(logits_c, c, reduction="none").mean(0).sum()


def _task_loss(model: ConceptBottleneckModel, logits_y: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if model.n_classes == 2:
        return nn.functional.binary_cross_entropy_with_logits(logits_y[:, 0], y.float())
    return nn.functional.cross_entropy(logits_y, y)


def _fit(model, params, data, train_idx, val_idx, cfg, device, loss_fn) -> dict:
    """Mini-batch Adam with early stopping on validation loss; restores the best weights."""
    X, C, y = data
    params = list(params)
    opt = torch.optim.Adam(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(cfg.seed)
    tr = torch.tensor(np.asarray(train_idx), dtype=torch.long, device=device)
    va = torch.tensor(np.asarray(val_idx), dtype=torch.long, device=device)
    best, best_state, bad, history = math.inf, None, 0, []
    for epoch in range(cfg.max_epochs):
        model.train()
        order = tr[torch.randperm(len(tr), generator=gen).to(device)]
        for start in range(0, len(order), cfg.batch_size):
            b = order[start:start + cfg.batch_size]
            opt.zero_grad()
            loss = loss_fn(model, X[b], C[b], y[b])
            loss.backward()
            opt.step()
        val = _evaluate(model, loss_fn, X, C, y, va)
        history.append(val)
        if val < best - 1e-5:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"epochs_run": len(history), "best_epoch": int(np.argmin(history)) + 1,
            "best_val_loss": float(best), "val_loss": [float(v) for v in history]}


@torch.no_grad()
def _evaluate(model, loss_fn, X, C, y, idx, batch_size: int = 16384) -> float:
    model.eval()
    total, n = 0.0, 0
    for start in range(0, len(idx), batch_size):
        b = idx[start:start + batch_size]
        total += float(loss_fn(model, X[b], C[b], y[b])) * len(b)
        n += len(b)
    return total / n

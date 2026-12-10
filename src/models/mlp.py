"""Model B: small MLP on frozen MERT embeddings.

The encoder is *not* trained here -- embeddings are extracted once and cached
(`src.features.mert`), so an epoch is a few seconds instead of hours.  The MLP is
the architecture from the project spec: Linear(dim, 128) -> ReLU -> Dropout(0.2)
-> Linear(128, n_labels), trained with BCEWithLogitsLoss and sigmoid inference.

Embeddings are standardised with a scaler fitted on the training split only;
this is a numerical convenience, not a change to the architecture, and it is
saved with the checkpoint so inference reproduces it exactly.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(slots=True)
class MlpConfig:
    hidden_dim: int = 128
    dropout: float = 0.2
    lr: float = 1e-3
    batch_size: int = 32
    max_epochs: int = 50
    early_stop_patience: int = 8
    weight_decay: float = 0.0
    selection_metric: str = "macro_f1"  # macro_f1 | macro_ap | loss
    pos_weight: float = 0.0  # >0 scales the positive term in BCEWithLogitsLoss

    def to_dict(self) -> dict:
        return asdict(self)


def _torch():
    import torch

    return torch


class MlpClassifier:
    """Thin wrapper so the rest of the codebase never touches tensors."""

    def __init__(self, in_dim: int, n_labels: int, cfg: MlpConfig, scaler=None) -> None:
        torch = _torch()
        from torch import nn

        self.cfg = cfg
        self.in_dim = int(in_dim)
        self.n_labels = int(n_labels)
        self.scaler = scaler
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, self.n_labels),
        )
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net.to(self.device)

    def _prepare(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float32)
        if self.scaler is not None:
            X = self.scaler.transform(X).astype(np.float32)
        return X

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 512) -> np.ndarray:
        torch = _torch()
        X = self._prepare(X)
        self.net.eval()
        out = []
        with torch.no_grad():
            for start in range(0, X.shape[0], batch_size):
                batch = torch.from_numpy(X[start : start + batch_size]).to(self.device)
                out.append(torch.sigmoid(self.net(batch)).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, self.n_labels), dtype=np.float32)

    def save(self, path: Path) -> None:
        torch = _torch()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "config": self.cfg.to_dict(),
                "in_dim": self.in_dim,
                "n_labels": self.n_labels,
                "scaler": self.scaler,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> "MlpClassifier":
        torch = _torch()
        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        model = cls(int(blob["in_dim"]), int(blob["n_labels"]), MlpConfig(**blob["config"]), scaler=blob.get("scaler"))
        model.net.load_state_dict(blob["state_dict"])
        return model


def train_mlp(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    *,
    cfg: MlpConfig,
    n_labels: int,
    seed: int = 441,
    labels: list[str] | None = None,
    verbose: bool = False,
) -> tuple[MlpClassifier, list[dict], int]:
    """Train with Adam + BCEWithLogitsLoss, early-stop on validation macro F1.

    Returns ``(best_model, history, best_epoch)``.  ``history`` has one row per
    epoch (train loss, val loss, val macro F1) and is what the training-curve
    figure is drawn from.
    """
    torch = _torch()
    from sklearn.metrics import average_precision_score, f1_score
    from sklearn.preprocessing import StandardScaler

    torch.manual_seed(seed)
    np.random.seed(seed)

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    Y_train_t = torch.from_numpy(np.asarray(Y_train, dtype=np.float32))
    Y_val_t = torch.from_numpy(np.asarray(Y_val, dtype=np.float32))

    scaler = StandardScaler().fit(X_train)
    model = MlpClassifier(X_train.shape[1], n_labels, cfg, scaler=scaler)
    optimizer = torch.optim.Adam(model.net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    pos_weight = torch.tensor(float(cfg.pos_weight)) if cfg.pos_weight > 0 else None
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    X_train_scaled = scaler.transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)

    generator = torch.Generator().manual_seed(seed)
    n = X_train_scaled.shape[0]
    history: list[dict] = []
    best_state = copy.deepcopy(model.net.state_dict())
    best_f1, best_epoch, epochs_without_improvement = -1.0, -1, 0

    for epoch in range(1, cfg.max_epochs + 1):
        model.net.train()
        permutation = torch.randperm(n, generator=generator)
        total_loss = 0.0
        for start in range(0, n, cfg.batch_size):
            idx = permutation[start : start + cfg.batch_size]
            batch_x = torch.from_numpy(X_train_scaled[idx.numpy()]).to(model.device)
            batch_y = Y_train_t[idx].to(model.device)
            optimizer.zero_grad()
            loss = loss_fn(model.net(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * batch_x.shape[0]
        train_loss = total_loss / max(n, 1)

        model.net.eval()
        with torch.no_grad():
            val_logits = model.net(torch.from_numpy(X_val_scaled).to(model.device))
            val_loss = float(loss_fn(val_logits, Y_val_t.to(model.device)).item())
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
            val_pred = (val_probs >= 0.5).astype(np.int8)
        y_val_int = np.asarray(Y_val, dtype=np.int8)
        val_f1 = float(f1_score(y_val_int, val_pred, average="macro", zero_division=0))
        ap_values = [
            average_precision_score(y_val_int[:, i], val_probs[:, i])
            for i in range(n_labels)
            if y_val_int[:, i].sum() > 0
        ]
        val_ap = float(np.mean(ap_values)) if ap_values else 0.0

        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
             "val_macro_f1": val_f1, "val_macro_ap": val_ap}
        )
        if verbose:
            print(f"epoch {epoch:3d} train {train_loss:.4f} val {val_loss:.4f} macroF1 {val_f1:.4f}")

        score = {"macro_f1": val_f1, "macro_ap": val_ap, "loss": -val_loss}.get(cfg.selection_metric)
        if score is None:
            raise ValueError(f"unknown selection_metric {cfg.selection_metric!r}")
        if score > best_f1 + 1e-6:
            best_f1, best_epoch, epochs_without_improvement = score, epoch, 0
            best_state = copy.deepcopy(model.net.state_dict())
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stop_patience:
                break

    model.net.load_state_dict(best_state)
    model.net.eval()
    return model, history, best_epoch

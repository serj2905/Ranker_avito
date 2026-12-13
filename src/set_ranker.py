"""SetRanker with LambdaLoss and action/contact supervision."""

from contextlib import contextmanager
from io import BytesIO
import os

import numpy as np
import pandas as pd

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

EPOCHS, BATCH, LR = 5, 128, 0.001
CUTOFF = 10
DROP = ["cross_local_share", "m_location_mass", "pctr_repeat"]


@contextmanager
def deterministic(seed):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    old = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    with torch.random.fork_rng(), sdpa_kernel(SDPBackend.MATH):
        try:
            torch.use_deterministic_algorithms(True)
            torch.manual_seed(seed)
            yield device
        finally:
            torch.use_deterministic_algorithms(old, warn_only=warn)


def search_batches(sizes, order, batch_size, device):
    """Pad complete searches to the longest list in each batch."""
    starts = np.cumsum(sizes) - sizes
    for start in range(0, len(order), batch_size):
        groups = order[start : start + batch_size]
        positions = np.arange(sizes[groups].max())
        valid = positions < sizes[groups, None]
        indices = np.where(valid, starts[groups, None] + positions, 0)
        yield torch.as_tensor(indices, device=device), torch.as_tensor(valid, device=device)


class SetRanker(nn.Module):
    """DCNv2 matrix crosses followed by position-free, within-search attention."""

    def __init__(self, n_features, missing, width=64, heads=4, dropout=0.1):
        super().__init__()
        self.register_buffer("center", torch.zeros(n_features))
        self.register_buffer("scale", torch.ones(n_features))
        self.register_buffer("missing", torch.tensor(missing, dtype=torch.long))
        self.project = nn.Sequential(
            nn.Linear(n_features + len(missing), width), nn.LayerNorm(width)
        )
        self.cross = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.encoder = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=width * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3))

    def forward(self, x, mask):
        x = x.masked_fill(~mask.unsqueeze(-1), 0)
        missing = x.isnan()
        # A feature never varying in training has no learned response to future drift.
        scaled = (x - self.center) / self.scale.clamp_min(1e-6)
        scaled = scaled.masked_fill(missing | (self.scale == 0), 0).clamp(-5, 5)
        features = torch.cat((scaled, missing.index_select(-1, self.missing).float()), dim=-1)
        original = state = self.project(features)
        for layer in self.cross:
            state = state + original * layer(state)
        state = self.encoder(state, src_key_padding_mask=~mask)
        logits = self.head(state)
        score = logits[..., 0].masked_fill(~mask, 0)
        auxiliary = logits[..., 1:].masked_fill(~mask.unsqueeze(-1), 0)
        return score, auxiliary


def _discount(rank):
    return (rank <= CUTOFF) / torch.log2(1.0 + rank.float())


def ranking_loss(scores, target, mask, aux, pos_weight):
    """Mean over informative searches. True mask entries are real candidates."""
    scores = scores.masked_fill(~mask, 0)
    target = target.float().masked_fill(~mask, 0)
    size = mask.sum(1).clamp_min(1)
    informative = target.amax(1) > target.masked_fill(~mask, float("inf")).amin(1)
    rank = torch.arange(1, scores.size(1) + 1, device=scores.device)
    ideal = (target.sort(descending=True).values * _discount(rank)).sum(1).clamp_min(1)
    pairs = mask[:, :, None] & mask[:, None, :]
    diff = scores[:, None, :] - scores[:, :, None]  # score_j - score_i
    # LambdaLoss with the exact linear-gain NDCG@10 swap weight, including
    # boundary-crossing pairs. Detach the discrete ranking from gradients.
    order = (
        scores.detach().masked_fill(~mask, -torch.inf).argsort(dim=1, descending=True, stable=True)
    )
    discount = _discount(1 + order.argsort(dim=1))
    gains = (target[:, :, None] - target[:, None, :]).clamp_min(0)
    delta = (discount[:, :, None] - discount[:, None, :]).abs()
    weight = gains * delta * pairs / ideal[:, None, None]
    loss_per_search = (F.softplus(diff) * weight).sum((1, 2)) / size
    labels = torch.stack((target > 0, target == 3), dim=2).float()
    bce = F.binary_cross_entropy_with_logits(
        aux.masked_fill(~mask.unsqueeze(-1), 0),
        labels,
        pos_weight=pos_weight,
        reduction="none",
    )
    loss_per_search = loss_per_search + 0.1 * (bce.mean(2) * mask).sum(1) / size
    return (loss_per_search * informative).sum() / informative.sum().clamp_min(1)


def _inputs(rows, sizes, columns=None):
    sizes = np.asarray(sizes)
    if (
        sizes.ndim != 1
        or sizes.dtype.kind not in "iu"
        or not len(sizes)
        or np.any(sizes <= 0)
        or sizes.sum() != len(rows)
    ):
        raise ValueError("Expected complete, contiguous, nonempty searches")
    if (
        rows.empty
        or not rows.columns.is_unique
        or not all(isinstance(c, str) for c in rows)
        or {"target", "search_id", "item_id"} & set(rows)
        or (columns is not None and list(rows) != columns)
    ):
        raise ValueError("Invalid or mismatched feature names")
    values = rows.to_numpy(dtype=np.float32, na_value=np.nan, copy=False)
    if np.isinf(values).any():
        raise ValueError("Use NaN for missing values")
    return values, sizes.astype(np.int64)


def _training_stats(values):
    # Work column by column to avoid a full float64 copy. A column unseen in
    # training contributes no learned scale. Missing flags use training data only.
    center = np.zeros(values.shape[1], dtype=np.float32)
    scale = np.zeros_like(center)
    missing = []
    for i, column in enumerate(values.T):
        observed = column[~np.isnan(column)]
        if len(observed):
            center[i] = observed.mean(dtype=np.float64)
            std = observed.std(dtype=np.float64)
            if std > 1e-6:
                scale[i] = std
            if len(observed) < len(column):
                missing.append(i)
    return center, scale, missing


def _train(values, target, sizes, seed):
    center, scale, missing = _training_stats(values)
    config = dict(n_features=values.shape[1], missing=missing)
    with deterministic(seed) as device:
        model = SetRanker(**config)
        model.center.copy_(torch.from_numpy(center))
        model.scale.copy_(torch.from_numpy(scale))
        model.to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        rng = np.random.default_rng(seed)
        x = torch.as_tensor(values, device=device)
        y = torch.as_tensor(target, dtype=torch.float32, device=device)
        counts = torch.stack(((y > 0).sum(), (y == 3).sum()))
        weights = ((len(y) - counts) / counts.clamp_min(1)).sqrt().clamp(1, 20)
        for _ in range(EPOCHS):
            losses = []
            order = rng.permutation(len(sizes))
            for idx, mask in search_batches(sizes, order, BATCH, device):
                scores, aux = model(x[idx], mask)
                loss = ranking_loss(scores, y[idx], mask, aux, weights)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                losses.append(loss.detach())
            if not torch.isfinite(torch.stack(losses).mean()):
                raise FloatingPointError("Nonfinite SetRanker training loss")
        return model.cpu().state_dict(), config


def _prune(state, config, names):
    """Slice the input projection, its missing flags and its normalization together."""
    keep = [i for i, name in enumerate(names) if name not in DROP]
    new_index = {old: i for i, old in enumerate(keep)}
    missing = config["missing"]
    flags = [len(names) + j for j, i in enumerate(missing) if i in new_index]
    config.update(n_features=len(keep), missing=[new_index[i] for i in missing if i in new_index])
    state["project.0.weight"] = state["project.0.weight"][:, keep + flags].contiguous()
    state["missing"] = torch.tensor(config["missing"], dtype=torch.long)
    for key in ("center", "scale"):
        state[key] = state[key][keep]
    return [names[i] for i in keep]


def fit(x, y, sizes, seed):
    """Train on full inputs and serialize the model with the selected subset."""
    values, sizes = _inputs(x, sizes)
    if not set(DROP).issubset(x.columns) or len(DROP) >= len(x.columns):
        raise ValueError("Unexpected SetRanker training schema")
    y = np.asarray(y)
    if y.shape != (len(x),) or not np.isin(y, [0, 1, 3]).all():
        raise ValueError("Expected one 0/1/3 label per row")
    starts = np.cumsum(sizes) - sizes
    if not (np.maximum.reduceat(y, starts) > np.minimum.reduceat(y, starts)).any():
        raise ValueError("No informative training searches")

    state, config = _train(values, y, sizes, seed)
    columns = _prune(state, config, list(x))
    checkpoint = dict(state_dict=state, architecture=config, columns=columns, seed=seed)
    out = BytesIO()
    torch.save(checkpoint, out)
    return out.getvalue()


@torch.inference_mode()
def predict(test: pd.DataFrame, test_sizes: np.ndarray, blob: bytes) -> np.ndarray:
    checkpoint = torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
    values, sizes = _inputs(test, test_sizes, checkpoint["columns"])
    # Earlier bundles included two settings for a disabled residual connection.
    config = checkpoint["architecture"]
    if config.pop("anchor", None) is not None:
        raise ValueError("Unexpected stacking anchor")
    config.pop("residual_scale", None)
    with deterministic(checkpoint["seed"]) as device:
        model = SetRanker(**config)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device).eval()
        x = torch.as_tensor(values, device=device)
        scores = []
        for idx, mask in search_batches(sizes, np.arange(len(sizes)), BATCH, device):
            pred, _ = model(x[idx], mask)
            scores.append(pred[mask])
        output = torch.cat(scores).cpu().numpy()
    if output.shape != (len(test),) or not np.isfinite(output).all():
        raise FloatingPointError("Invalid reranker scores")
    return output

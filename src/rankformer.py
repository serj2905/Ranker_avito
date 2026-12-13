"""RankFormer with a list token, action and conditional contact losses.

Based on Buyl, Missault & Sondag, https://arxiv.org/abs/2306.05808.
"""

from io import BytesIO

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import EMBEDDINGS, ID, TRAIN_DAYS
from .dataset import AUX, query_bank, read_slates
from .set_ranker import deterministic, search_batches

SEED = 123
BATCH = 256
MISSING_FLAGS = ["lag", "catlag", "histprice", "budget", "viewed_gap", "sim", "price", "share"]
DROP = ["seen", "bestbudget"]

# Selected by day-2 tuning. Frozen for the final fit.
PARAMS = dict(
    lr=0.0013108761493754346,
    epochs=7,
    projection=0.5316609351165535,
    attention=0.15295774002956225,
    auxiliary=0.7008435295227294,
    weight_decay=0.013786533417672468,
)


class Embeddings:
    """Materialize embeddings on the GPU only for repeated training passes."""

    def __init__(self, train=False):
        self.queries = query_bank()
        self.titles = np.load(EMBEDDINGS / "titles.npy", mmap_mode="c" if train else "r")
        if train:
            self.queries = torch.as_tensor(self.queries, device="cuda")
            self.titles = torch.from_numpy(self.titles).to("cuda")

    def fetch(self, codes):
        if torch.is_tensor(self.queries):
            return self.queries[codes[:, :, 1]], self.titles[codes[:, :, 0]].float()
        idx = codes.cpu().numpy()
        q = torch.as_tensor(self.queries[idx[:, :, 1]], device=codes.device)
        t = torch.as_tensor(self.titles[idx[:, :, 0]], device=codes.device)
        return q, t.float()


def _normalization(values, names):
    center = np.nanmean(values, axis=0, dtype=np.float64).astype(np.float32)
    scale = np.nanstd(values, axis=0, dtype=np.float64).clip(min=1e-5).astype(np.float32)
    return dict(names=names, center=center.tolist(), scale=scale.tolist())


class Slates:
    """Complete search lists, aligned to the candidate order of the tree models."""

    def __init__(self, *, ids=None, spec=None):
        is_test = ids is not None
        rows, self.sizes = read_slates("test" if is_test else "train")
        if is_test:
            if "target" in rows or not rows[ID].equals(ids):
                raise ValueError("Wrong RankFormer candidate keys")
            if spec is None:
                raise ValueError("Expected the fitted RankFormer normalization")
        elif set(rows.day.unique()) != set(TRAIN_DAYS) or not rows.target.isin([0, 1, 3]).all():
            raise ValueError("Invalid RankFormer history")
        if not rows.category.between(0, 255).all():
            raise ValueError("Unexpected category")

        self.codes = torch.as_tensor(rows[AUX].to_numpy(np.int64), device="cuda")
        self.target = (
            None if is_test else torch.as_tensor(rows.target.to_numpy(np.float32), device="cuda")
        )
        numeric = [name for name in rows if name not in ID + AUX + ["target"]]
        values = rows[numeric].to_numpy(np.float32, copy=True)
        flags = rows[MISSING_FLAGS].isna().to_numpy(np.float32)
        values = np.column_stack([values, flags])
        del rows
        names = numeric + ["missing_" + name for name in MISSING_FLAGS]
        self.spec = spec if is_test else _normalization(values, names)
        self.features = self._normalize(values, names)

    def _normalize(self, values, names):
        retained = [i for i, name in enumerate(names) if name in self.spec["names"]]
        if [names[i] for i in retained] != self.spec["names"]:
            raise ValueError("Unknown or reordered RankFormer features")
        # Normalize before dropping columns to match the fitted input order.
        center = np.zeros(len(names), np.float32)
        scale = np.ones(len(names), np.float32)
        center[retained], scale[retained] = self.spec["center"], self.spec["scale"]
        if not np.isfinite([center, scale]).all() or np.any(scale <= 0):
            raise ValueError("Invalid RankFormer normalization")
        values = torch.as_tensor(values, device="cuda")
        center, scale = (torch.tensor(v, device="cuda") for v in (center, scale))
        scaled = ((values - center) / scale).nan_to_num().clamp(-5, 5)
        if len(retained) < len(names):
            return scaled[:, retained].contiguous()
        return scaled

    def batches(self, rng=None):
        order = np.arange(len(self.sizes))
        if rng is not None:
            # Group long lists together to limit padding during training.
            order = rng.permutation(order)
            order = order[np.argsort(self.sizes[order] > 35, kind="stable")]
        return search_batches(self.sizes, order, BATCH, self.features.device)


class RankFormer(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.category = nn.Embedding(256, 8)
        self.projection = nn.Sequential(
            nn.Linear(768 * 4, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(PARAMS["projection"]),
        )
        self.input = nn.Sequential(nn.Linear(n_features + 32 + 8, 64), nn.LayerNorm(64), nn.SiLU())
        self.cross = nn.Linear(64, 64)
        self.attn = nn.TransformerEncoderLayer(
            64,
            4,
            128,
            PARAMS["attention"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.norm = nn.LayerNorm(64)
        self.head = nn.Linear(64, 4)
        self.context = nn.Linear(64, 2)
        width = self.cross.out_features
        self.token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        # A linear offset from the same token for every candidate would cancel
        # in the softmax. Mix candidate and list features before the activation.
        self.rerank = nn.Sequential(nn.Linear(width * 2, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, codes, mask, bank):
        q, t = bank.fetch(codes)
        pair = self.projection(torch.cat([q * 26, t * 26, (q - t).abs() * 65, q * t * 550], dim=2))
        h = self.input(torch.cat([x, self.category(codes[:, :, 2]), pair], dim=2))
        h = h * (1 + self.cross(h))
        h = torch.cat([self.token.expand(len(x), -1, -1), h], dim=1)
        full = self.norm(self.attn(h, src_key_padding_mask=~F.pad(mask, (1, 0), value=True)))
        context, items = full[:, 0], full[:, 1:]
        score, action, contact, _ = self.head(items).unbind(2)
        joint = torch.cat([items, context[:, None].expand_as(items)], dim=2)
        score = score + self.rerank(joint).squeeze(2)
        active, _ = self.context(context).unbind(1)
        return score, action, contact, active


def _masked_mean(value, valid):
    return (value * valid).sum() / valid.sum().clamp_min(1)


def _auxiliary_loss(action, contact, active, y, mask):
    acted = (y > 0) & mask

    def bce(logits, t):
        return F.binary_cross_entropy_with_logits(logits, t.float(), reduction="none")

    # Probability of contact is conditional on an observed action.
    action_loss = _masked_mean(bce(action, acted), mask)
    contact_loss = _masked_mean(bce(contact, y == 3), acted)
    activity_loss = bce(active, acted.any(1)).mean()
    return 2 * action_loss + 0.15 * contact_loss + 0.12 * activity_loss


def objective(outputs, y, mask, weight):
    score, action, contact, active = outputs
    informative = y.masked_fill(~mask, 0).amax(1) > y.masked_fill(~mask, 9).amin(1)
    aux = _auxiliary_loss(action, contact, active, y, mask)
    y = y.masked_fill(~mask, 0)
    k = torch.arange(1, y.size(1) + 1, device=y.device)
    discount = (k <= 10) / torch.log2(k + 1.0)
    ideal = (y.sort(descending=True).values * discount).sum(1).clamp_min(1)
    logp = score.masked_fill(~mask, -1.0e6).log_softmax(1)
    primary = _masked_mean(-(y * logp).sum(1) / ideal, informative)
    return primary + weight * aux


def _pruned_checkpoint(model, spec):
    """Prune the numeric projection and preserve the category and text inputs."""
    names = spec["names"]
    if not set(DROP).issubset(names) or len(names) != 68:
        raise ValueError("Unexpected RankFormer training schema")
    keep = [i for i, name in enumerate(names) if name not in DROP]
    reduced = {key: [spec[key][i] for i in keep] for key in ("names", "center", "scale")}
    state = model.cpu().state_dict()
    weights = state["input.0.weight"]
    columns = keep + list(range(len(names), weights.shape[1]))
    state["input.0.weight"] = weights[:, columns].contiguous()
    checkpoint = dict(state=state, features=len(keep), mode="rf_token", seed=SEED, params=PARAMS)
    buffer = BytesIO()
    torch.save(checkpoint, buffer)
    return buffer.getvalue(), reduced


def fit():
    """Fit on all training lists, returning pruned weights and their normalization."""
    train = Slates()
    bank = Embeddings(train=True)
    with deterministic(SEED) as device:
        model = RankFormer(train.features.size(1)).to(device)
        rng = np.random.default_rng(SEED)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=PARAMS["lr"], weight_decay=PARAMS["weight_decay"]
        )
        for epoch in range(PARAMS["epochs"]):
            if epoch == PARAMS["epochs"] - 1:
                for group in optimizer.param_groups:
                    group["lr"] = PARAMS["lr"] * 0.45
            losses = []
            for idx, mask in train.batches(rng):
                optimizer.zero_grad(set_to_none=True)
                output = model(train.features[idx], train.codes[idx], mask, bank)
                loss = objective(output, train.target[idx], mask, PARAMS["auxiliary"])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.detach())
            if not torch.isfinite(torch.stack(losses).mean()):
                raise FloatingPointError("Nonfinite RankFormer loss")
        return _pruned_checkpoint(model, train.spec)


@torch.inference_mode()
def predict(ids, blob, spec):
    data = Slates(ids=ids, spec=spec)
    bank = Embeddings()
    checkpoint = torch.load(BytesIO(blob), map_location="cpu", weights_only=True)
    if (
        checkpoint["seed"] != SEED
        or checkpoint["mode"] != "rf_token"
        or checkpoint["features"] != data.features.shape[1]
    ):
        raise ValueError("Unexpected RankFormer checkpoint")
    with deterministic(SEED) as device:
        model = RankFormer(checkpoint["features"])
        model.load_state_dict(checkpoint["state"])
        model.to(device).eval()
        scores = []
        for i, mask in data.batches():
            score = model(data.features[i], data.codes[i], mask, bank)[0]
            scores.append(score[mask])
        pred = torch.cat(scores).cpu().numpy()
    if pred.shape != (len(ids),) or not np.isfinite(pred).all():
        raise ValueError("Invalid RankFormer scores")
    return pred

"""Search context for SetRanker: history, prices and comparisons with other listings."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import EMBEDDINGS, FEATURES, ID, KEYS
from .text import text_ids

HISTORY = FEATURES / "history"
PREFIXES = ("qr_", "hist_", "bayes_", "price_", "time_", "pctr_", "cross_")
RAW = ["day", "item_id", "target", "category", "location_id", "pctr", "price"]
CURRENT = [
    "day",
    *KEYS,
    "search_size",
    "category",
    "location_id",
    "pctr",
    "price",
    "item_age_days",
    "query_coverage",
    "query_char3_coverage",
    "title_precision",
    "e5_cosine",
    "e5_percentile",
    "user_item_views_7d",
    "price_similarity",
]
ITEM_STRENGTH = 10.0
GROUP_STRENGTH = 200.0


def _validate(rows):
    groups = rows.groupby("search_id", sort=False)
    if (
        rows.empty
        or rows[ID].isna().any().any()
        or rows.duplicated(KEYS).any()
        or groups.day.nunique().ne(1).any()
        or not groups.day.transform("size").eq(rows.search_size).all()
    ):
        raise ValueError("Invalid or incomplete search")


def zscore(values, ids):
    series = values.astype("float64")
    group = series.groupby(ids, sort=False)
    scale = group.transform("std", ddof=0)
    z = (series - group.transform("mean")) / scale.where(scale > 1e-10)
    return z.mask(series.notna() & scale.le(1e-10), 0.0)


def _within(rows):
    """Only fields from candidates in the current complete search."""
    search = rows.search_id
    out = {}
    coverage = rows.query_coverage
    group = coverage.groupby(search, sort=False)
    out["qr_coverage_rank"] = group.rank(ascending=False)
    out["qr_coverage_z"] = zscore(coverage, search)
    out["qr_coverage_gap"] = group.transform("max") - coverage
    out["qr_precision_pct"] = rows.title_precision.groupby(search, sort=False).rank(pct=True)
    coverage_char = rows.query_char3_coverage
    out["qr_char_pct"] = coverage_char.groupby(search, sort=False).rank(pct=True)
    out["qr_char_vs_mean"] = coverage_char - coverage_char.groupby(search, sort=False).transform(
        "mean"
    )
    e5 = rows.e5_cosine.astype(float)
    semantic = e5.groupby(search, sort=False)
    out["qr_semantic_vs_median"] = e5 - semantic.transform("median")
    out["qr_semantic_spread"] = semantic.transform("std", ddof=0)
    age = np.log1p(rows.item_age_days.clip(lower=0))
    out["qr_age_ratio"] = np.exp(age - age.groupby(search, sort=False).transform("median"))

    price = rows.price.where(rows.price.gt(0))
    log_price = np.log(price)
    out["price_search_z"] = zscore(log_price, search)
    out["price_to_cheapest"] = log_price - log_price.groupby(search, sort=False).transform("min")
    out["price_to_local"] = log_price - log_price.groupby(
        [search, rows.location_id], sort=False
    ).transform("median")
    peers = price.where(rows.e5_percentile.ge(0.75)).groupby(search, sort=False).transform("median")
    out["price_to_semantic_peers"] = np.log(price / peers)

    pctr = rows.pctr
    pctr_group = pctr.groupby(search, sort=False)
    out["pctr_rank"] = pctr_group.rank(ascending=False)
    mass = pctr_group.transform("sum")
    out["pctr_share"] = pctr / mass.where(mass > 0)
    out["pctr_vs_median"] = pctr - pctr_group.transform("median")
    out["pctr_spread"] = pctr_group.transform("std", ddof=0)
    out["pctr_in_location"] = pctr.groupby([search, rows.location_id], sort=False).rank(pct=True)
    out["pctr_text_adjusted"] = pctr * rows.e5_percentile
    out["pctr_budget_adjusted"] = pctr * rows.price_similarity
    out["pctr_repeat"] = pctr * np.log1p(rows.user_item_views_7d)

    # Fixed bins. No population quantiles estimated on the current split.
    segment = np.floor(np.log2(price))
    age_band = np.floor(age / np.log(4.0))
    local = [search, rows.category, rows.location_id]
    out["cross_local_share"] = (
        search.groupby(local, sort=False).transform("size") / rows.search_size
    )
    out["cross_local_price_peers"] = search.groupby([*local, segment], sort=False).transform("size")
    out["cross_segment_age_peers"] = search.groupby(
        [search, rows.category, segment, age_band], sort=False
    ).transform("size")
    out["cross_local_age_pct"] = age.groupby(local, sort=False).rank(pct=True)
    out["cross_budget_age"] = out["price_search_z"] * age
    return out


def _past(rows, raw, day):
    """History for day d. Never use targets from d-1 or test rows as history."""
    past = raw.loc[raw.day.lt(day) & raw.day.le(4), RAW]
    mature = past.loc[past.day.le(day - 2)]
    if not mature.target.isin([0, 1, 3]).all():
        raise ValueError("Missing or invalid mature targets")
    # Restrict only item-level work. Priors and price references use ALL shows.
    items = rows.item_id.unique()
    seen = past.loc[past.item_id.isin(items)].copy()
    lag = day - seen.day
    seen["lag1"] = lag.eq(1)
    seen["lag3"] = lag.between(1, 3)
    seen["decay"] = np.exp2(-lag / 2.0)
    labeled = seen.loc[seen.day.le(day - 2)].copy()
    labeled["action"] = labeled.target.gt(0)
    labeled["contact"] = labeled.target.eq(3)
    labeled["discounted"] = labeled.target * labeled.decay
    labeled["lag2"] = labeled.target.where(labeled.day.eq(day - 2), 0)
    impressions = seen.groupby("item_id", sort=False).agg(
        shows=("day", "size"),
        latest=("day", "max"),
        lag1=("lag1", "sum"),
        recent=("lag3", "sum"),
        weighted=("decay", "sum"),
        avg_pctr=("pctr", "mean"),
    )
    feedback = labeled.groupby("item_id", sort=False).agg(
        labeled_count=("target", "size"),
        total=("target", "sum"),
        actions=("action", "sum"),
        contacts=("contact", "sum"),
        weighted=("discounted", "sum"),
        lag2=("lag2", "sum"),
    )
    exposure = impressions.reindex(rows.item_id).set_axis(rows.index)
    outcomes = feedback.reindex(rows.item_id).set_axis(rows.index).fillna(0.0)
    labeled_count = outcomes.labeled_count.where(outcomes.labeled_count > 0)
    shows = exposure.shows.fillna(0.0)
    out = dict(
        hist_shows=shows,
        hist_n=outcomes.labeled_count,
        hist_sum=outcomes.total,
        hist_mean=outcomes.total / labeled_count,
        hist_action_rate=outcomes.actions / labeled_count,
        hist_contact_rate=outcomes.contacts / labeled_count,
    )
    for column, values, count in (
        ("target", mature.target, outcomes.total),
        ("action", mature.target.gt(0), outcomes.actions),
        ("contact", mature.target.eq(3), outcomes.contacts),
    ):
        prior = float(values.mean()) if len(values) else 0.0
        cat = values.groupby(mature.category, sort=False).agg(["sum", "size"])
        smooth = (cat["sum"] + GROUP_STRENGTH * prior) / (cat["size"] + GROUP_STRENGTH)
        local = rows.category.map(smooth).fillna(prior)
        if column == "target":
            out["bayes_prior"] = local
        out["bayes_" + column] = (count + ITEM_STRENGTH * local) / (
            outcomes.labeled_count + ITEM_STRENGTH
        )
    out["bayes_cold"] = outcomes.labeled_count.eq(0)
    out["bayes_confidence"] = outcomes.labeled_count / (outcomes.labeled_count + ITEM_STRENGTH)

    valid = past.loc[past.price.gt(0)]
    log_price = np.log(rows.price.where(rows.price.gt(0)))
    for key in ("category", "location_id"):
        ref = valid.groupby(key, sort=False).price.median()
        out["price_to_" + key] = log_price - np.log(rows[key].map(ref))
    keys = ["category", "location_id"]
    joint = valid.groupby(keys, sort=False).price.median()
    med = joint.reindex(pd.MultiIndex.from_frame(rows[keys])).to_numpy(dtype=float)
    out["price_to_catloc"] = log_price - np.log(med)

    recent = exposure.recent.fillna(0.0)
    out["time_since_show"] = day - exposure.latest
    out["time_lag1"] = exposure.lag1.fillna(0.0)
    out["time_shows3"] = recent
    out["time_trend"] = out["time_lag1"] - (recent - out["time_lag1"]) / 2.0
    out["time_exp_shows"] = exposure.weighted.fillna(0.0)
    out["time_exp_gain"] = outcomes.weighted
    out["time_lag2_gain"] = outcomes.lag2
    out["pctr_past"] = exposure.avg_pctr
    out["pctr_vs_past"] = rows.pctr - exposure.avg_pctr
    return out


def build_day(rows, raw):
    """Pure daily builder. Current rows need no target, and raw is train only."""
    _validate(rows)
    (day,) = rows.day.unique()
    current = rows[CURRENT].reset_index(drop=True).copy()
    for name in ("category", "location_id"):
        current[name] = pd.to_numeric(current[name], errors="coerce")
    out = pd.DataFrame({**_within(current), **_past(current, raw, int(day))}, dtype="float32")
    if np.isinf(out.to_numpy()).any():
        raise ValueError("Non-finite extra features")
    out.index = rows.index
    return out[[name for prefix in PREFIXES for name in out if name.startswith(prefix)]]


def load_history(rows):
    """Attach precomputed features by day and pair of IDs in the caller's row order."""
    _validate(rows)
    pieces = []
    for day, keys in (
        rows[[*KEYS, "day", "search_size"]].reset_index(drop=True).groupby("day", sort=False)
    ):
        stored = pd.read_parquet(HISTORY / f"day{day}.parquet", use_threads=False)
        aligned = keys[KEYS].merge(
            stored,
            on=KEYS,
            how="left",
            sort=False,
            validate="one_to_one",
            indicator=True,
        )
        if not aligned["_merge"].eq("both").all():
            raise ValueError(f"Unknown candidate on day {day}")
        part = aligned.drop(columns=[*KEYS, "_merge", "_size"])
        if not np.array_equal(aligned["_size"], keys.search_size):
            raise ValueError("Incomplete cached search")
        part.index = keys.index
        pieces.append(part)
    out = pd.concat(pieces, verify_integrity=True).sort_index()
    out.index = rows.index
    return out


def write_history(rows, raw):
    HISTORY.mkdir(parents=True, exist_ok=True)
    for day, group in rows.groupby("day", sort=False):
        values = build_day(group, raw)
        stored = pd.concat([group[KEYS], group.search_size.rename("_size"), values], axis=1)
        stored.to_parquet(HISTORY / f"day{day}.parquet", index=False)


def market_features(rows):
    """Price, budget and engagement relative to competing listings."""
    search = rows.search_id

    def group(x):
        return x.groupby(search, sort=False)

    if not group(search).transform("size").eq(rows.search_size).all():
        raise ValueError("Incomplete slates")
    pctr = rows.pctr.clip(0.001, 0.999)
    odds = np.log(pctr / (1 - pctr))
    spread = group(odds).transform("std", ddof=0)
    local = [search, rows.location_id]
    log_price = np.log(rows.price.where(rows.price > 0))
    budget = rows.price_vs_user_logcat_median_7d
    gap = budget.abs()
    seen = rows.user_item_views_7d.gt(0)
    views = np.log1p(rows.user_logcat_views_7d.clip(lower=0))
    age = np.log1p(rows.item_age_days.clip(lower=0))
    # Descriptive pCTR thresholds, with lexical-order-independent ties.
    rank = group(pctr).rank(method="min", ascending=False)
    edge = group(pctr.where(rank <= 10)).transform("min")
    viewed_median = group(log_price.where(seen)).transform("median")
    median = group(log_price).transform("median")
    match = np.exp(-gap)
    # Same-location and price competition versus otherwise stronger items.
    strong = pctr.ge(edge)
    top_price = group(log_price.where(strong)).transform("median")
    popularity = pctr.groupby(local, sort=False).transform("sum") - pctr
    rival = (group(pctr).transform("sum") - pctr).clip(lower=0.001)
    return pd.DataFrame(
        {
            "m_logit_z": (odds - group(odds).transform("mean")) / (0.15 + spread),
            "m_edge": (pctr - edge) / (0.02 + group(pctr).transform("std", ddof=0)),
            "m_head_strength": group(pctr.where(strong)).transform("mean") - edge,
            "m_top_gap": odds - group(odds).transform("max"),
            "m_location_mass": popularity / rival,
            "m_location_gap": pctr - pctr.groupby(local, sort=False).transform("max"),
            "m_location_seen": seen.groupby(local, sort=False).transform("sum") - seen.astype(int),
            "m_head_price": log_price - top_price,
            "m_price_rarity": np.log1p(
                search.groupby([search, rows.price], sort=False).transform("size")
            ),
            "m_age": age - group(age).transform("median"),
            "m_viewed_price": log_price - viewed_median,
            "m_budget_edge": gap - group(gap).transform("min"),
            "m_budget_seen": (log_price - viewed_median).abs() - gap,
            "m_budget_confidence": match * views,
            "m_budget_context": (median - (log_price - budget)).clip(-3, 3) * rows.price_percentile,
            "m_recent": np.exp(-rows.user_item_hours_since_view / 48).fillna(0),
            "m_repeat_strength": np.log1p(rows.user_item_views_7d) / (1 + views),
            "m_pctr_disagreement": rows.pctr_z - rows.e5_cosine_z,
        },
        index=rows.index,
        dtype="float32",
    )


def _compare(titles, title_ids, features):
    vectors = titles[title_ids].astype(np.float32)
    norm = np.sqrt(np.einsum("ijk,ijk->ij", vectors, vectors))
    vectors /= norm.clip(min=1e-7)[:, :, None]
    valid = (title_ids > 0) & (norm > 0)
    other = valid[:, :, None] & valid[:, None, :] & ~np.eye(title_ids.shape[1], dtype=bool)
    similarity = (vectors @ vectors.transpose(0, 2, 1)).clip(-1, 1)
    price, pctr, z, age, query, digit, views, lag = features.transpose(2, 0, 1)

    def mean(w, y):
        finite = np.isfinite(y)
        num = (w * np.where(finite, y, 0)).sum(-1)
        den = (w * finite).sum(-1)
        return np.divide(num, den, out=np.zeros_like(num, dtype=np.float32), where=den > 0)

    def delta(x):
        return x[:, :, None] - x[:, None, :]

    def best(mask, value):
        return np.where(mask.any(-1), np.where(mask, value, -np.inf).max(-1), 0)

    # Cosines after projecting each title off the shared query direction.
    query_product = query[:, :, None] * query[:, None, :]
    scale = np.sqrt((1 - query**2).clip(min=1e-6))
    variant = ((similarity - query_product) / (scale[:, :, None] * scale[:, None, :])).clip(-1, 1)
    gap = delta(np.log(np.where(price > 0, price, np.nan)))
    price_ok = np.isfinite(gap)
    proximity = np.where(price_ok, np.exp(-np.abs(gap)), 0)
    semantic = other * np.exp(32 * (similarity - 1))
    # A missing price or query number should not exclude a semantic competitor.
    agreement = 1 - 0.7 * np.nan_to_num(np.abs(delta(digit)))
    local = semantic * agreement * np.where(price_ok, proximity, 1)
    close = other & (similarity >= 0.94) & (proximity >= 0.6)
    center = mean(other, similarity)
    pctr_diff = delta(pctr)

    # Every viewed item is excluded from its own profile by the pair mask.
    history = np.log1p(np.nan_to_num(views).clip(min=0))
    history *= np.exp2(-np.nan_to_num(lag, nan=72).clip(0, 168) / 72)
    seen = other * history[:, None, :]
    return dict(
        center=center,
        nearest=best(other, similarity),
        density=np.log1p(semantic.sum(-1)),
        variant=mean(semantic, variant),
        close=np.log1p(close.sum(-1)),
        pctr=mean(local, pctr_diff),
        pctr_z=mean(local, delta(z)),
        pctr_win=mean(local, np.where(np.isfinite(pctr_diff), np.sign(pctr_diff), np.nan)),
        query=mean(local, delta(query)),
        digit=mean(semantic, delta(digit)),
        age=mean(local, delta(np.log1p(age.clip(min=0)))),
        discount=-mean(semantic, gap),
        local_discount=-mean(local, gap),
        dominated=np.log1p((close & (gap > 0) & (pctr_diff < 0)).sum(-1)),
        seen=np.log1p(seen.sum(-1)),
        seen_best=best(seen > 0, similarity),
        seen_lift=mean(seen, similarity - center[:, :, None]),
        seen_variant=mean(seen, variant),
        seen_discount=-mean(seen * semantic, gap),
        seen_affinity=mean(seen * price_ok, proximity * semantic),
    )


def peer_features(rows, title_ids=None):
    """Return finite float32 features aligned to rows. Empty comparisons contribute zero."""
    if "target" in rows:
        raise ValueError("Remove target before computing peer features")
    _validate(rows)
    if title_ids is None:
        _, title_ids = text_ids(rows)
    title_ids = np.asarray(title_ids)
    if title_ids.shape != (len(rows),) or (title_ids < 0).any():
        raise ValueError("Invalid title identifiers")
    titles = np.load(EMBEDDINGS / "titles.npy", mmap_mode="r")
    cols = [
        "price",
        "pctr",
        "pctr_z",
        "item_age_days",
        "e5_cosine",
        "query_digit_coverage",
        "user_item_views_7d",
        "user_item_hours_since_view",
    ]
    values = rows[cols].to_numpy(dtype=np.float32, na_value=np.nan)
    # Canonical ordering stabilizes floating point reductions under row permutations.
    order = rows[KEYS].reset_index(drop=True).sort_values(KEYS).index.to_numpy()
    sizes = rows.search_size.to_numpy(np.int64)
    output = {}
    with threadpool_limits(limits=1, user_api="blas"):
        for width in np.unique(sizes):
            groups = order[sizes[order] == width].reshape(-1, width)
            step = max(1, 12000 // width)
            for start in range(0, len(groups), step):
                idx = groups[start : start + step]
                for name, result in _compare(titles, title_ids[idx], values[idx]).items():
                    if name not in output:
                        output[name] = np.empty(len(rows), dtype=np.float32)
                    output[name][idx] = result
    frame = pd.DataFrame(output, index=rows.index).add_prefix("peer_")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Nonfinite peer features")
    return frame

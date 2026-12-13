"""Build and load the fixed data splits and their ranking features."""

import hashlib

import numpy as np
import pandas as pd

from . import DATA, EMBEDDINGS, FEATURES, ID, KEYS, SLATES, TEST_DAYS, TRAIN_DAYS, context, text
from .context import zscore

AUX = ["tid", "qid", "category"]
DAYS = {"train": TRAIN_DAYS, "test": TEST_DAYS}
TRAIN_DIGEST = "f0da21f81a4effbf9782ca9af67eeaf7b9d072b6c20eca5fce4577457714ca83"
TEST_DIGEST = "094fb9baa801182403126a572b155086c5154d67f888d2da0bc58fb43b766641"
LABEL_DIGEST = "5f2b2f009a32ce211c9083b22efbcf20b489bdb5013c04d8422958bc58236cc0"


def prepare():
    """Rebuild day-level slates, then the 56 tree inputs and historical features."""
    _write_slates()
    # BM25 and historical statistics include impressions with no actions.
    corpus = text.TitleBM25.fit(pd.read_csv(DATA / "train.csv", usecols=ID + ["title"]))
    raw = pd.read_csv(DATA / "train.csv", usecols=context.RAW)
    for side in DAYS:
        print("Preparing", side, flush=True)
        rows = _tree_features(side, corpus)
        context.write_history(rows, raw)
        rows.to_parquet(FEATURES / f"{side}.parquet", index=False)
        del rows


def group_sizes(rows, size_column="search_size"):
    sizes = rows.groupby("search_id", sort=False).size().to_numpy()
    contiguous = rows.search_id.ne(rows.search_id.shift()).sum()
    if len(sizes) != contiguous or not np.array_equal(np.repeat(sizes, sizes), rows[size_column]):
        raise ValueError("Non-contiguous or incomplete searches")
    return sizes


def load(side):
    """Return all tree inputs with their contiguous group sizes."""
    rows = pd.read_parquet(FEATURES / f"{side}.parquet")
    if set(rows.day.unique()) != set(DAYS[side]):
        raise ValueError("Unexpected days in feature table")
    if side == "train":
        if hashlib.sha256(rows.target.to_numpy().tobytes()).hexdigest() != LABEL_DIGEST:
            raise ValueError("Training labels do not match the fixed data split")
    elif "target" in rows:
        raise ValueError("Unexpected labels on test")
    return rows, group_sizes(rows)


def set_inputs(rows):
    """Build the 162 pre-pruning inputs in checkpoint order. Reuse text IDs for E5 peers."""
    expected = TRAIN_DIGEST if "target" in rows else TEST_DIGEST
    rows = rows.drop(columns="target", errors="ignore")
    base = rows.drop(columns=[*ID, "category", "location_id"]).astype("float32")
    for name in (
        "price",
        "item_age_days",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
        "user_item_views_7d",
        "nearest_age",
    ):
        base[name] = np.log1p(base[name].clip(lower=0))
    ids = text.text_ids(rows)
    texts = text.load_texts(rows, ids)
    blocks = [
        base,
        context.load_history(rows),
        context.market_features(rows),
        context.peer_features(rows, ids[1]),
        text.intent_features(rows, texts),
    ]
    values = pd.concat(blocks, axis=1, verify_integrity=True)
    digest = hashlib.sha256(repr(list(values)).encode())
    digest.update(pd.util.hash_pandas_object(rows[ID], index=False).to_numpy())
    digest.update(values.to_numpy(np.float32).tobytes(order="F"))
    if values.shape != (len(rows), 162) or digest.hexdigest() != expected:
        raise ValueError("Feature mismatch for the fixed ranking dataset")
    return values, texts


def _tree_features(side, corpus):
    """Return train rows ordered by key or test rows in their original CSV order."""
    train = side == "train"
    rows = pd.read_csv(DATA / f"{side}.csv", dtype={"search_id": str, "item_id": str})
    if (
        set(rows.day) != set(DAYS[side])
        or rows[ID].isna().any().any()
        or rows.duplicated(KEYS).any()
        or rows.groupby("search_id", sort=False).day.nunique().gt(1).any()
    ):
        raise ValueError(f"Invalid candidate keys or periods in {side}")
    if train:
        if not rows.target.isin([0, 1, 3]).all():
            raise ValueError("Invalid relevance label")
        groups = rows.groupby("search_id", sort=False).target
        rows = rows.loc[groups.transform("min") < groups.transform("max")].sort_values(ID)
        del groups
        rows.reset_index(drop=True, inplace=True)
    metadata = rows[ID + (["target"] if train else [])]
    semantic = _semantic(rows, train)
    base = text.text_rank_features(rows)
    # Test CSV has no missing user flags and pandas infers integer columns.
    # Training used floating-point inputs on both sides.
    for field in (
        "user_known",
        "user_history_present",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
    ):
        base[field] = base[field].astype("float64")
    features = pd.concat([base, corpus.transform(rows), semantic], axis=1)
    features = _relative(features, rows.search_id)
    return pd.concat([metadata, features, text.title_features(rows)], axis=1, verify_integrity=True)


def _semantic(rows, train):
    days = TRAIN_DAYS if train else TEST_DAYS
    cols = ID + ["qid", "tid", "sim"]
    pieces = []
    for day in days:
        slate = pd.read_parquet(SLATES / f"day{day}.parquet", columns=cols)
        current = rows.loc[rows.day == day, ID]
        matched = current.merge(slate, on=ID, how="left", sort=False, validate="one_to_one")
        if matched.tid.isna().any() or matched.qid.isna().any():
            raise ValueError(f"Unmatched E5 candidates for day {day}")
        matched.index = current.index
        pieces.append(matched)
    aligned = pd.concat(pieces, verify_integrity=True).loc[rows.index]
    scores = aligned.sim.copy()
    if train:
        # Batched E5 scoring and the shared vector bank differ by < 1e-6 for
        # a few pairs. Preserve the original feature values at tree thresholds.
        saved = pd.read_parquet(FEATURES / "e5_pairs.parquet")
        selected = pd.MultiIndex.from_frame(aligned[ID]).get_indexer(
            pd.MultiIndex.from_frame(saved[ID])
        )
        if (selected < 0).any() or saved.duplicated(ID).any():
            raise ValueError("Invalid cached E5 pair keys")
        pd.testing.assert_frame_equal(
            aligned.iloc[selected].reset_index(drop=True), saved[cols], check_exact=True
        )
        np.testing.assert_allclose(saved.e5_cosine, saved.sim, atol=1e-6, rtol=0)
        scores.iloc[selected] = saved.e5_cosine.to_numpy()
    # Missing pairs count in the denominator, matching the original E5 encoder.
    rank = scores.groupby(rows.search_id, sort=False).rank(pct=True, na_option="top")
    return pd.DataFrame(
        {
            "e5_cosine": scores,
            "e5_percentile": rank.where(scores.notna()).astype("float32"),
        }
    )


def _relative(x, ids):
    out = x.copy(deep=False)
    ranks = x[["pctr_percentile", "bm25_percentile", "e5_percentile"]]
    out["rank_mean"] = ranks.mean(axis=1)
    out["rank_range"] = ranks.max(axis=1) - ranks.min(axis=1)
    out["top_quartile_votes"] = ranks.ge(0.75).sum(axis=1)
    for col in ("pctr", "bm25", "e5_cosine", "query_char3_coverage"):
        out[col + "_z"] = zscore(x[col], ids)
        out[col + "_gap"] = x[col].groupby(ids, sort=False).transform("max") - x[col]
    price = x.price.where(x.price.gt(0))
    out["round_price"] = np.select([price.mod(n).eq(0) for n in (1000, 100, 10)], [3, 2, 1], 0)
    out["log_price_gap"] = np.log(price / price.groupby(ids, sort=False).transform("median"))
    out["freshness"] = x.item_age_days.groupby(ids, sort=False).rank(ascending=False, pct=True)
    out["view_lag"] = x.user_item_hours_since_view - x.user_logcat_hours_since_view
    out["budget_gap"] = x.price_vs_user_logcat_median_7d.abs()
    out["budget_rank"] = out.budget_gap.groupby(ids, sort=False).rank(pct=True)
    viewed = price.where(x.user_item_views_7d.gt(0)).groupby(ids, sort=False).transform("median")
    out["viewed_gap"] = np.log(price / viewed).abs()
    # A local timestamp cluster can indicate a batch of very similar offers.
    ordered = x.item_age_days.sort_values(kind="stable")
    by_search = ordered.groupby(ids.reindex(ordered.index), sort=False)
    out["nearest_age"] = pd.concat([by_search.diff(), -by_search.diff(-1)], axis=1).min(axis=1)
    return out


def query_bank():
    return np.vstack([np.zeros((1, 768), np.float32), np.load(EMBEDDINGS / "queries.npy")])


def adjacent_gaps(search_id, pctr):
    """Compute adjacent gaps before the float32 cast used in the stored tables."""
    ordered = pctr.sort_values(kind="stable").groupby(search_id, sort=False)
    return pd.DataFrame({"p_down": ordered.diff(), "p_up": -ordered.diff(-1)}).reindex(pctr.index)


def distinct_gaps(rows):
    """Find strictly lower and higher neighbours using the persisted precision."""
    search_id, pctr = rows.search_id, rows.pctr
    gaps = rows[["p_down", "p_up"]].copy()
    tied = pd.DataFrame({"search": search_id, "pctr": pctr}).duplicated(keep=False)
    if tied.any():
        # Only the endpoints of a run of equal scores touch a distinct level.
        # A missing neighbour stays NaN, including in an all-equal search.
        block = gaps.loc[tied]
        groups = [search_id.loc[tied], pctr.loc[tied]]
        gaps.loc[tied] = block.where(block.gt(0)).groupby(groups, sort=False).transform("max")
    return gaps


def _slate_features(df):
    """RankFormer inputs from a full day of impressions, including inactive searches."""
    search = df.search_id

    def by(x):
        return x.groupby(search, sort=False)

    size = by(search).transform("size")
    title = df.title
    price = np.log(df.price.where(df.price > 0))
    budget = df.price_vs_user_logcat_median_7d
    age = np.log1p(df.item_age_days.clip(lower=0))
    fresh = np.log1p(df.item_age_days.clip(0, 7))
    title_length = title.str.len()
    digit_count = title.str.count(r"\d")
    query_length = df["query"].str.len()
    views = df.user_item_views_7d
    out = dict(
        qsize=size,
        known=df.user_known,
        has_history=df.user_history_present,
        act=np.log1p(df.user_views_7d),
        views=np.log1p(views),
        seen=(views > 0).astype(float),
        catviews=np.log1p(df.user_logcat_views_7d),
        share=df.user_logcat_view_share_7d,
        lag=np.log1p(df.user_item_hours_since_view),
        catlag=np.log1p(df.user_logcat_hours_since_view),
        histprice=np.log1p(df.user_logcat_median_view_price_7d),
        budget=budget,
        absbudget=budget.abs(),
        hasbudget=budget.notna(),
        bestbudget=by(budget.abs()).rank(pct=True),
        history_distance=budget.abs() - by(budget.abs()).transform("min"),
        viewed_gap=(price - by(price.where(views > 0)).transform("median")).abs(),
        seen_count=by(views.gt(0)).transform("sum"),
        frac_age=df.item_age_days % 1,
        fresh=fresh,
        free=df.price.eq(0),
        rnd=np.select([df.price.mod(i).eq(0) for i in [1000, 100, 10]], [3, 2, 1], 0),
        deltap=price - by(price).transform("median"),
        qlen=query_length,
        qdigits=df["query"].str.count(r"\d"),
        title_digits=digit_count,
        title_words=title.str.count(r"\w+"),
        punct=title.str.count(r"[^\w ]"),
        caps=title.str.count("[А-ЯЁA-Z]"),
        new=title.str.contains(r"(?i)\bнов(?:ый|ое|ая|ые|ого|ых)\b"),
        title_copies=title.groupby([search, title], sort=False).transform("size"),
        q_in_title=pd.Series(
            [int(bool(q) and q in t) for q, t in zip(df["query"].str.lower(), title.str.lower())],
            index=df.index,
        ),
    )
    for col, val in dict(pctr=df.pctr, price=price, age=age, length=title_length).items():
        out[col] = val
        out[col + "_z"] = zscore(val, search)
        out[col + "_rank"] = by(val).rank(pct=True)
        if col == "pctr":
            out["spread"] = by(val).transform("std", ddof=0)
            out["p_gap"] = by(val).transform("max") - val
            out["pr"] = 1 / by(val).rank(ascending=False)
            out["gap_ratio"] = out["p_gap"] / out["spread"].clip(lower=0.0001)
            out["p_logit"] = np.log((val + 0.001) / (1.001 - val))
            out["p_logit_z"] = zscore(out["p_logit"], search)
            out["p_logit_rank_gap"] = out["p_logit_z"] - out["pctr_z"]
            out["p_budget"] = out["pctr_z"] / (budget.abs() + 1)
            out["p_seen"] = out["pctr_z"] * views.gt(0)
            out.update(adjacent_gaps(search, val).items())
    return pd.DataFrame(out, dtype=np.float32)


def _write_slates():
    SLATES.mkdir(exist_ok=True, parents=True)
    query_vectors = query_bank()
    title_vectors = np.load(EMBEDDINGS / "titles.npy", mmap_mode="r")
    title_index = pd.Index(pd.read_parquet(EMBEDDINGS / "titles.parquet").title)
    query_index = pd.Index(pd.read_parquet(EMBEDDINGS / "queries.parquet")["query"])
    for side, days in DAYS.items():
        path = DATA / f"{side}.csv"
        raw = pd.read_csv(
            path,
            dtype={"search_id": str, "item_id": str, "query": str, "title": str},
            keep_default_na=False,
            na_values={
                name: [""]
                for name in pd.read_csv(path, nrows=0)
                if name not in ID + ["query", "title"]
            },
        )
        if (
            raw.search_id.nunique() != raw.search_id.ne(raw.search_id.shift()).sum()
            or set(raw.day.unique()) != set(days)
            or raw.duplicated(KEYS).any()
        ):
            raise ValueError(f"Incomplete or unordered candidate rows in {side}")
        for day in days:
            df = raw.loc[raw.day == day].reset_index(drop=True)
            tids = title_index.get_indexer(df.title.str.strip())
            query = df["query"].str.strip()
            qids = query_index.get_indexer(query) + 1
            if (tids < 0).any() or np.any((qids == 0) & query.ne("")):
                raise ValueError("Missing text")
            x = _slate_features(df.drop(columns="target", errors="ignore"))
            if np.isinf(x.to_numpy()).any():
                raise ValueError("Infinite data")
            keys = df[ID + ["category"] + (["target"] if side == "train" else [])].assign(
                tid=tids, qid=qids
            )
            df = pd.concat([keys, x], axis=1)
            _enrich(df, query_vectors, title_vectors)
            df.to_parquet(SLATES / f"day{day}.parquet", index=False)
            print("Day", day, len(df), flush=True)
        del raw


def _enrich(df, query_vectors, title_vectors):
    similarity = np.empty(len(df), np.float32)
    for i in range(0, len(df), 16384):
        batch = df.iloc[i : i + 16384]
        titles = title_vectors[batch.tid].astype(np.float32)
        titles /= np.linalg.norm(titles, axis=1, keepdims=True).clip(min=1e-6)
        similarity[i : i + len(batch)] = np.einsum("ij,ij->i", titles, query_vectors[batch.qid])
    search = df.search_id
    df["sim"] = pd.Series(similarity).mask((df.qid == 0) | (df.tid == 0))
    df["sim_z"] = zscore(df.sim, search).astype(np.float32)
    df["sim_rank"] = df.sim.groupby(search, sort=False).rank(pct=True).astype(np.float32)
    df["sim_p"] = df.sim_z * df.pctr_z
    df["sim_gap"] = df.sim.groupby(search, sort=False).transform("max") - df.sim
    sizes = df.groupby("search_id", sort=False).size()
    if len(sizes) != search.ne(search.shift()).sum() or sizes.max() > 128:
        raise ValueError("Invalid RankFormer search sizes")


def read_slates(side):
    """Load complete RankFormer searches, aligning test rows to the tree predictions."""
    days = DAYS[side]
    rows = pd.concat([pd.read_parquet(SLATES / f"day{d}.parquet") for d in days], ignore_index=True)
    if set(rows.day.unique()) != set(days):
        raise ValueError("Day mismatch")
    if side == "test":
        keys = pd.read_parquet(FEATURES / "test.parquet", columns=ID + ["e5_cosine"])
        rows = keys.merge(
            rows.drop(columns="target", errors="ignore"),
            on=ID,
            how="left",
            sort=False,
            validate="1:1",
        )
        if rows.tid.isna().any():
            raise ValueError("Unmatched candidate")
        np.testing.assert_allclose(
            rows.pop("e5_cosine"), rows.sim, rtol=0, atol=2e-5, equal_nan=True
        )
    rows[["p_down", "p_up"]] = distinct_gaps(rows)
    return rows, group_sizes(rows, "qsize")

"""Blend ranker scores, pack the test top ten and evaluate saved validation ranks."""

import base64
import zlib
from hashlib import file_digest, sha256

import numpy as np
import pandas as pd

from . import DATA, ID, KEYS, MODEL, SUBMISSION

CUTOFF = 10


def _read_candidates(name, columns):
    return pd.read_csv(
        DATA / name, usecols=columns, dtype=dict.fromkeys(KEYS, str), keep_default_na=False
    )


def _checked_parquet(name, checksum):
    path = MODEL / name
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != checksum:
            raise ValueError(f"Checksum mismatch for {path}")
    return pd.read_parquet(path)


def _check_scores(scores, count):
    if np.shape(scores) != (count,) or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per candidate")


def _standardize(values, searches):
    series = pd.Series(np.asarray(values, dtype="float64"), index=searches.index)
    grouped = series.groupby(searches, sort=False)
    scale = grouped.transform("std", ddof=0)
    centered = series - grouped.transform("mean")
    return (centered / scale.where(scale > 1e-10)).fillna(0.0).to_numpy()


def _normalize_blend(values, starts, sizes):
    """Keep the original NumPy reduction order for the final RankFormer blend."""
    values = np.asarray(values, dtype="float64")
    center = np.add.reduceat(values, starts) / sizes
    residual = values - np.repeat(center, sizes)
    scale = np.sqrt(np.add.reduceat(residual * residual, starts) / sizes)
    return residual / np.repeat(np.where(scale > 1e-10, scale, np.inf), sizes)


def _shortlist(ids, tree_scores, starts, sizes):
    """Pick up to 12 items per search, keeping the original row order for BGE."""
    groups = np.repeat(np.arange(len(sizes)), sizes)
    lexical = pd.factorize(ids.item_id, sort=True)[0]
    order = np.lexsort((lexical, -tree_scores, groups))
    keep = np.arange(len(ids)) - starts[groups] < 12
    return np.sort(order[keep])


def _bge_adjustment(ids, texts, positions, cache):
    if cache["day"] != 8 or cache["pairs"] != len(positions):
        raise ValueError("Unexpected BGE shortlist")
    saved = _checked_parquet("bge.parquet", cache["sha256"])
    pairs = ids.iloc[positions].reset_index(drop=True)
    pd.testing.assert_frame_equal(saved[ID], pairs)
    queries, titles = texts
    pairs = pairs.assign(query=queries[positions], title=titles[positions])
    csv = pairs.to_csv(index=False, lineterminator="\n")
    if sha256(csv.encode("utf-8")).hexdigest() != cache["inputs"]:
        raise ValueError("The BGE shortlist or input texts have changed")

    valid = pairs["query"].fillna("").str.strip().ne("") & pairs.title.fillna("").str.strip().ne("")
    if not np.array_equal(saved.valid, valid) or not np.isfinite(saved.score).all():
        raise ValueError("Invalid cached BGE scores or text mask")
    logits = saved.score.astype("float64").where(valid)
    grouped = logits.groupby(pairs.search_id, sort=False)
    centered = (logits - grouped.transform("mean")) / (grouped.transform("std", ddof=0) + 1.0)
    delta = np.zeros(len(ids))
    delta[positions] = centered.where(valid, 0.0).astype("float32")
    return 0.09 * delta + 0.045 * np.minimum(delta, 0)


def combine(ids, texts, cat, xgb, sets, rf, cache):
    """Blend raw tree margins, mean SetRanker predictions and RankFormer scores."""
    sizes = ids.groupby("search_id", sort=False).size().to_numpy()
    if ids.empty or ids.search_id.ne(ids.search_id.shift()).sum() != len(sizes):
        raise ValueError("Expected complete contiguous searches")
    starts = sizes.cumsum() - sizes
    for scores in (cat, xgb, sets, rf):
        _check_scores(scores, len(ids))

    cat, xgb, neural = (_standardize(v, ids.search_id) for v in (cat, xgb, sets))
    agree = np.maximum.reduceat(np.minimum(cat, neural), starts) > 1.7
    gate = 0.10 * np.repeat(agree, sizes)
    adaptive = (0.50 - gate) * cat + 0.15 * xgb + (0.35 + gate) * neural
    base = _normalize_blend(adaptive, starts, sizes)
    rankformer = _normalize_blend(rf, starts, sizes)
    core = _normalize_blend(0.80 * base + 0.20 * rankformer, starts, sizes)
    positions = _shortlist(ids, 0.75 * cat + 0.25 * xgb, starts, sizes)
    return core + _bge_adjustment(ids, texts, positions, cache)


def verify(ids, scores, reference_hash):
    """Check all test scores against the frozen reference."""
    _check_scores(scores, len(ids))
    reference = _checked_parquet("reference.parquet", reference_hash)
    pd.testing.assert_frame_equal(reference[ID], ids[ID])
    expected = reference.five.to_numpy()
    np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-10)
    print("Verified", len(ids), "scores, max error", np.max(np.abs(scores - expected)))


def _pack_top10(table):
    """Encode positions relative to the lexically sorted candidate keys."""
    digest = sha256()
    for search, item in table[KEYS].itertuples(index=False, name=None):
        digest.update(f"{len(search)}:{search}{len(item)}:{item}".encode("utf-8"))

    searches = table.groupby("search_id", sort=False)
    largest = searches.size().max()
    dtype = "u1" if largest <= 256 else "<u2" if largest <= 65536 else "<u4"
    ranked = table.assign(position=searches.cumcount()).sort_values(
        ["search_id", "score", "item_id"], ascending=[True, False, True]
    )
    top = ranked.groupby("search_id", sort=False).head(CUTOFF)
    indices = top.position.to_numpy(dtype=dtype).tobytes()
    encoded = base64.b64encode(zlib.compress(indices, level=9)).decode("ascii")
    return f"BOOTCAMP-TOP10-1\n{digest.hexdigest()}\n{encoded}\n", len(top)


def export(ids, scores, out, *, verify=False):
    """Match the test keys and write or verify the packed submission."""
    _check_scores(scores, len(ids))
    table = ids[ID].assign(score=np.asarray(scores)).sort_values(KEYS, ignore_index=True)
    keys = table[KEYS]
    if keys.empty or keys.duplicated().any() or keys.isna().any().any() or keys.eq("").any().any():
        raise ValueError("Empty or duplicate test keys")
    expected = _read_candidates("test.csv", ID)[ID].sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(table[ID], expected, check_dtype=False, check_exact=True)
    packet, count = _pack_top10(table)
    path = out / "submission-top10.txt"
    if verify and (SUBMISSION / path.name).read_text(encoding="ascii") != packet:
        raise ValueError("Top ten differs from the original ranking")
    if verify and out == SUBMISSION:
        print(path, len(table), "rows,", count, "verified positions")
        return
    if path.exists():
        if path.read_text(encoding="ascii") != packet:
            raise ValueError(f"Different packet already exists: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="ascii", newline="\n") as dest:
            dest.write(packet)
    print(path, len(table), "rows,", count, "positions")


def validation_rows(rows):
    """Align training candidates and any analysis columns with the saved validation ranks."""
    rows = rows.loc[rows.day.isin([2, 3, 4])]
    active = rows.groupby("search_id", sort=False).target.transform("max").gt(0)
    rows = rows.loc[active].sort_values(ID, ignore_index=True)
    with np.load(MODEL / "validation.npz", allow_pickle=False) as data:
        keys = pd.util.hash_pandas_object(rows[ID], index=False).to_numpy()
        if sha256(keys.tobytes()).hexdigest() != data["keys"].item():
            raise ValueError("Validation key mismatch")
        rows["rank"] = data["position"]
    return rows


def search_metrics(rows, positions):
    """Score active searches. Position zero means outside the top ten."""
    positions = np.asarray(positions)
    if positions.shape != (len(rows),) or positions.dtype.kind not in "iu":
        raise ValueError("Expected one integer position per candidate")
    if (positions < 0).any() or (positions > CUTOFF).any():
        raise ValueError("Expected positions 0 through 10")
    ideal = rows.groupby("search_id", sort=False).target.rank(method="first", ascending=False)
    discount = np.r_[0.0, 1 / np.log2(np.arange(2, CUTOFF + 2))]
    gains = pd.DataFrame(
        {
            "dcg": rows.target * discount[positions],
            "ideal": rows.target * discount[ideal.where(ideal <= CUTOFF, 0).astype(int)],
            "hits": rows.target.eq(3) & (positions > 0),
        }
    )
    searches = gains.groupby([rows.day, rows.search_id]).sum()
    return pd.DataFrame({"ndcg": searches.dcg / searches.ideal, "hits": searches.hits})


def evaluate():
    """Recompute NDCG@10 and contacts from saved ranks on active validation searches."""
    rows = validation_rows(_read_candidates("train.csv", [*ID, "target"]))
    searches = search_metrics(rows, rows["rank"])
    scores = searches.ndcg.groupby("day").mean()
    hits = searches.hits.groupby("day").sum()
    for day in scores.index:
        print(f"Day {day}   NDCG@10 {scores[day]:.6f}   contacts {hits[day]}")
    print(f"Ensemble   mean NDCG@10 {scores.mean():.6f}   contacts {hits.sum()}")

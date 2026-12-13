"""Feature contracts: use mature labels and keep complete searches isolated."""

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src import ID, KEYS, context, text
from src.context import PREFIXES, RAW, build_day, load_history


def slate(day=3):
    return pd.DataFrame(
        dict(
            day=day,
            search_id="q",
            item_id=["a", "b", "c"],
            search_size=3,
            category="1",
            location_id=["11", "11", "22"],
            pctr=[0.4, 0.4, 0.2],
            price=[100, 200, 0],
            item_age_days=[0.0, 1.0, 90.0],
            query_coverage=[0.2, 0.5, 0.5],
            query_char3_coverage=[0.1, 0.7, 0.4],
            title_precision=[0.3, 0.4, 0.5],
            e5_cosine=[0.7, 0.9, 0.8],
            e5_percentile=[1 / 3, 1.0, 2 / 3],
            user_item_views_7d=[1, 0, 0],
            price_similarity=[0.5, 1.0, np.nan],
            target=[0, 3, 0],
        ),
        index=[32, 7, 18],
    )


def history():
    return pd.DataFrame(
        [
            [0, "a", 3, 1, 11, 0.1, 100],
            [1, "a", 0, 1, 11, 0.2, 200],
            [1, "b", 0, 1, 11, 0.3, 300],
            [1, "outside", 1, 2, 11, 0.1, 10],
            [2, "a", 1, 1, 11, 0.6, 250],
            [3, "a", 3, 1, 11, 0.5, 600],
            [4, "a", 3, 1, 11, 0.5, 999],
        ],
        columns=RAW,
    )


def test_current_and_immature_targets_cannot_change_features():
    rows = slate()
    raw = history()
    base = build_day(rows, raw)
    raw.loc[raw.day.ge(2), "target"] = np.nan
    raw.loc[raw.day.ge(3), ["price", "pctr", "category", "location_id"]] = 99999
    raw.loc[raw.day.ge(3), "item_id"] = "b"
    changed = build_day(rows.assign(target=[3, 1, 3]), raw)
    pd.testing.assert_frame_equal(changed, base, check_exact=True)
    pd.testing.assert_frame_equal(build_day(rows, raw.loc[raw.day.lt(3)]), base, check_exact=True)
    raw.loc[raw.day.eq(0), "target"] = 0
    assert build_day(rows, raw).hist_sum.iloc[0] == 0 < base.hist_sum.iloc[0]


def test_all_shows_mature_labels_and_shrinkage_use_different_cutoffs():
    f = build_day(slate(), history())
    assert f.index.equals(slate().index)
    assert set(f.dtypes) == {np.dtype("float32")}
    assert all(any(name.startswith(prefix) for name in f) for prefix in PREFIXES)
    assert not np.isinf(f.to_numpy()).any()
    a = f.loc[32]
    assert a.hist_shows == 3 and a.hist_n == 2 and a.hist_sum == 3
    assert a.hist_mean == 1.5 and a.hist_action_rate == a.hist_contact_rate == 0.5
    assert a.pctr_past == pytest.approx(0.3)
    assert a.time_lag1 == 1 and a.time_shows3 == 3 and a.time_since_show == 1
    assert a.time_exp_gain == pytest.approx(3 * 2 ** (-1.5))
    # The extra out-of-slate item must contribute to the global prior.
    prior = (3 + 200 * (4 / 4)) / (3 + 200)
    assert a.bayes_target == pytest.approx((3 + 10 * prior) / 12)
    cold = f.loc[18]
    assert cold.bayes_cold == 1 and cold.hist_n == 0 and np.isnan(cold.hist_mean)
    assert cold.bayes_target == pytest.approx(prior)
    assert np.isnan(cold.price_to_catloc)
    assert a.price_to_catloc == pytest.approx(np.log(100 / 225))
    assert a.price_to_location_id == pytest.approx(np.log(100 / 200))
    assert a.pctr_rank == 1.5 and a.pctr_share == pytest.approx(0.4)
    assert a.cross_local_share == pytest.approx(2 / 3)
    assert a.qr_coverage_rank == 3


def test_no_exposure_before_first_day_and_no_test_history():
    f = build_day(slate(0), history())
    assert (f[["hist_n", "hist_shows", "bayes_target", "time_exp_gain"]] == 0).all().all()
    assert f[["pctr_past", "price_to_category", "time_since_show"]].isna().all().all()
    check = slate(12).drop(columns="target")
    mixed = pd.concat([history(), history().assign(day=8, target=3)], ignore_index=True)
    a = build_day(check, history())
    pd.testing.assert_frame_equal(build_day(check, mixed), a, check_exact=True)
    assert a.time_shows3.eq(0).all() and a.time_since_show.loc[32] == 8


def test_invariant_to_order_and_other_searches():
    rows = slate()
    others = rows.assign(search_id="other", pctr=0.99, price=1, query_coverage=1.0)
    both = pd.concat([rows, others], ignore_index=True).sample(frac=1, random_state=5)
    got = build_day(both, history()).loc[[0, 1, 2]]
    pd.testing.assert_frame_equal(got, build_day(rows, history()).reset_index(drop=True))
    with pytest.raises(ValueError):
        build_day(rows.iloc[:2], history())
    with pytest.raises(ValueError):
        build_day(rows.assign(item_id="a"), history())


def test_cache_requires_complete_and_matching_keys():
    rows = slate()
    expected = build_day(rows, history())
    stored = pd.concat([rows[KEYS], rows.search_size.rename("_size"), expected], axis=1)
    with patch("src.context.pd.read_parquet", return_value=stored.iloc[::-1]):
        pd.testing.assert_frame_equal(load_history(rows), expected, check_exact=True)
        with pytest.raises(ValueError):
            load_history(rows.iloc[:2].assign(search_size=2))
        with pytest.raises(ValueError):
            load_history(rows.assign(item_id=["x", "y", "z"]))


def text_slate(query, titles, search="a"):
    return pd.DataFrame(
        {
            "day": 0,
            "search_id": search,
            "item_id": [str(j) for j in range(len(titles))],
            "query": query,
            "title": titles,
            "search_size": len(titles),
        }
    )


def test_model_capacity_variants_and_accessories():
    rows = text_slate(
        "айфон 14 про 128 гб",
        [
            "iPhone14 Pro 128GB",
            "iPhone 13 mini 256GB",
            "Чехол для iPhone 14 Pro",
            "",
            None,
        ],
    )
    block = text.intent_features(rows)
    # Both "iphone 14" and "pro 128" match as adjacent word/number pairs.
    assert block.loc[0, "intent_model_hit"] == 2
    assert (
        block.loc[
            0,
            [
                "intent_unit_hit",
                "intent_variant_hit",
                "intent_coverage",
                "intent_precision",
            ],
        ]
        .eq(1)
        .all()
    )
    assert (
        block.loc[
            1,
            [
                "intent_model_conflict",
                "intent_unit_conflict",
                "intent_variant_conflict",
            ],
        ]
        .eq(1)
        .all()
    )
    assert block.intent_accessory.tolist() == [0, 0, 1, 0, 0]
    assert block.loc[2, "intent_unit_conflict"] == 0
    assert block.loc[3:].eq(0).all().all()
    assert block.dtypes.eq(np.dtype("float32")).all()
    assert np.isfinite(block.to_numpy()).all()


def test_units_sizes_and_rare_terms():
    units = text.intent_features(text_slate("кабель 1,5 м", ["Кабель 150см", "Кабель 5 м", "150"]))
    assert units.intent_unit_hit.tolist() == [1, 0, 0]
    assert units.intent_unit_conflict.tolist() == [0, 1, 0]
    assert units.intent_missing_accessory.tolist() == [0, 0, 1]
    sizes = text.intent_features(
        text_slate(
            "куртка синяя 116",
            [
                "Куртки 110–122",
                "Куртка на рост 90-100",
                "Синяя куртка [скрыто]",
            ],
        )
    )
    assert sizes.intent_in_range.tolist() == [1, 0, 0]
    assert sizes.intent_rarest_hit.tolist() == [0, 0, 1]
    assert sizes.intent_rare_coverage.iloc[2] > sizes.intent_rare_coverage.iloc[1]


def test_exact_order_and_no_statistics_from_other_searches():
    rows = text_slate("rtx 3090", ["RTX 3090", "Tesla", "Geforce RTX 4090"])
    baseline = text.intent_features(rows)
    other = text_slate("rtx 3090", ["RTX 3090"] * 8, search="b")
    mixed = pd.concat([rows, other], ignore_index=True).sample(frac=1, random_state=5)
    result = text.intent_features(mixed.assign(target=np.arange(len(mixed))))
    assert result.index.equals(mixed.index)
    pd.testing.assert_frame_equal(result.loc[rows.index], baseline, check_exact=True)
    for bad in [
        rows.iloc[:-1],
        rows.assign(item_id="x"),
        rows.assign(query=["a", "b", "c"]),
    ]:
        with pytest.raises(ValueError):
            text.intent_features(bad)


def test_lookup_uses_zero_for_missing_query_and_aligns_by_key(tmp_path, monkeypatch):
    a = text_slate("ноутбук", ["Asus ноутбук", "HP"])
    b = text_slate("", [""], "b")
    rows = pd.concat([a, b], ignore_index=True)
    source = rows[ID].assign(tid=[1, 2, 0], qid=[1, 1, 0], qsize=[2, 2, 1])
    source.iloc[::-1].to_parquet(tmp_path / "day0.parquet", index=False)
    pd.DataFrame({"title": ["", *a.title]}).to_parquet(tmp_path / "titles.parquet", index=False)
    pd.DataFrame({"query": ["ноутбук"]}).to_parquet(tmp_path / "queries.parquet", index=False)
    monkeypatch.setattr(text, "SLATES", tmp_path)
    monkeypatch.setattr(text, "QUERIES", tmp_path / "queries.parquet")
    keys = rows.drop(columns=["query", "title"])
    pd.testing.assert_frame_equal(text.intent_features(keys), text.intent_features(rows))
    with pytest.raises(ValueError):
        text.intent_features(keys.iloc[:1].assign(search_size=1))


@pytest.fixture
def rows(monkeypatch):
    frame = pd.DataFrame(
        {
            "day": [2, 2, 2, 3, 3, 3],
            "search_id": ["a", "a", "a", "b", "b", "c"],
            "item_id": ["4", "1", "3", "1", "3", "1"],
            "search_size": [3, 3, 3, 2, 2, 1],
            "price": [120, 100, 0, np.nan, 40, 100],
            "pctr": [0.2, 0.4, 0.1, 0.1, 0.1, 0.9],
            "pctr_z": [0, 1, -1, 0, 0, 0],
            "item_age_days": [1, 1, 0, np.nan, 1, 5],
            "e5_cosine": [0.8, 0.8, 0.6, 0.8, 0.8, 0.9],
            "query_digit_coverage": [1, 0, 1, np.nan, np.nan, 1],
            "user_item_views_7d": [0, 1, 0, 0, 2, 7],
            "user_item_hours_since_view": [np.nan, 4, np.nan, np.nan, np.nan, 8],
        },
        index=[42, 3, 5, 9, 8, 77],
    )
    keys = frame[ID].assign(tid=[1, 1, 2, 1, 1, 1], qid=1, qsize=frame.search_size)
    titles = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float16)

    def table(path, columns):
        assert columns == ID + ["qid", "tid", "qsize"]
        return keys[keys.day.eq(int(path.stem[3:]))].iloc[::-1][columns]

    monkeypatch.setattr(context.pd, "read_parquet", table)
    monkeypatch.setattr(context.np, "load", lambda path, mmap_mode: titles)
    return frame


def test_peer_order_and_slate_isolation(rows):
    baseline = context.peer_features(rows)
    assert baseline.index.equals(rows.index) and baseline.dtypes.eq("float32").all()
    assert all(c.startswith("peer_") for c in baseline)
    assert np.isfinite(baseline.to_numpy()).all()
    shuffled = context.peer_features(rows.sample(frac=1, random_state=5)).reindex(rows.index)
    pd.testing.assert_frame_equal(baseline, shuffled, check_exact=True)
    pd.testing.assert_frame_equal(
        baseline.iloc[:3], context.peer_features(rows.iloc[:3]), check_exact=True
    )


def test_peer_self_exclusion_local_margin_and_price(rows):
    out = context.peer_features(rows)
    assert (out.loc[3].filter(like="peer_seen") == 0).all()
    assert out.at[42, "peer_seen_lift"] == pytest.approx(0.5)
    assert out.at[42, "peer_seen_best"] == pytest.approx(1)
    assert out.at[42, "peer_seen_affinity"] == pytest.approx(100 / 120)
    assert out.at[42, "peer_pctr"] == pytest.approx(-0.2)
    assert out.at[42, "peer_dominated"] == pytest.approx(np.log(2))
    assert out.at[3, "peer_discount"] == pytest.approx(np.log(1.2))
    assert out.at[3, "peer_digit"] == pytest.approx(-1)


def test_peer_missing_values_and_singletons(rows):
    out = context.peer_features(rows)
    assert (out.loc[77] == 0).all()
    price_cols = [
        "peer_discount",
        "peer_local_discount",
        "peer_close",
        "peer_dominated",
        "peer_seen_affinity",
        "peer_seen_discount",
    ]
    assert (out.loc[[5, 9, 8], price_cols] == 0).all().all()
    assert out.at[9, "peer_seen_best"] == 1
    no_title = rows.iloc[:3].copy()
    no_title.loc[42, ["e5_cosine", "pctr", "pctr_z", "user_item_views_7d"]] = np.nan
    values = context.peer_features(no_title)
    assert values.at[42, "peer_pctr"] == values.at[42, "peer_variant"] == 0
    assert np.isfinite(values.to_numpy()).all()


def test_peer_missing_title_id_zero(rows):
    out = context.peer_features(rows.iloc[:3], title_ids=np.array([1, 0, 1]))
    assert (out.loc[3] == 0).all()
    assert (out.filter(like="peer_seen") == 0).all().all()


def test_peer_rejects_targets_partial_and_unmatched_rows(rows):
    with pytest.raises(ValueError, match="target"):
        context.peer_features(rows.assign(target=1))
    with pytest.raises(ValueError, match="incomplete"):
        context.peer_features(rows.iloc[1:])
    with pytest.raises(ValueError, match="text keys"):
        context.peer_features(rows.assign(item_id="unknown-" + rows.item_id))

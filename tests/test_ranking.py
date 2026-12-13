"""Regression checks for the selected feature set and ranker package."""

import base64
import hashlib
import json
import zlib
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from main import MEMBERS, load_bundle, main
from src import MODEL, ranking
from src.dataset import TEST_DIGEST, adjacent_gaps, distinct_gaps


@pytest.mark.skipif(not MODEL.is_dir(), reason="Requires local model files")
def test_model_matches_cached_shortlist():
    with ZipFile(MODEL / "five.zip") as bundle:
        assert set(bundle.namelist()) == MEMBERS | {"config.json"}
        spec = json.loads(bundle.read("config.json"))
        assert spec["tree_variant"] == "cut_097"
        assert spec["features"] == TEST_DIGEST
        assert len(spec["xgb"]["feature_names"]) == 38
        assert len(spec["rf"]["names"]) == 66
        assert spec["xgb"]["sha256"] == hashlib.sha256(bundle.read("relative.ubj")).hexdigest()
    checks = json.loads((MODEL / "checks.json").read_text())
    assert checks == {k: spec[k] for k in ("cache", "reference")}
    with (MODEL / "bge.parquet").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == checks["cache"]["sha256"]


def test_tied_pctr_keeps_precise_gaps_within_each_search():
    rows = pd.DataFrame(
        {"search_id": ["a"] * 4 + ["b"] * 2, "pctr": [0.1, 0.2, 0.2, 0.4, 0.2, 0.2]}
    )
    rows[["p_down", "p_up"]] = adjacent_gaps(rows.search_id, rows.pctr)
    np.testing.assert_array_equal(rows.p_down.iloc[1:3], [0.1, 0.0])
    gaps = distinct_gaps(rows)
    np.testing.assert_array_equal(gaps.p_up.iloc[1:3], [0.2, 0.2])
    np.testing.assert_array_equal(gaps.p_down.iloc[1:3], [0.1, 0.1])
    assert gaps.iloc[4:].isna().all().all()


@pytest.mark.skipif(not MODEL.is_dir(), reason="Requires local model files")
def test_bundle_loads_outside_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config, weights = load_bundle(MODEL)
    assert config["seeds"] == [42, 123]
    assert set(weights) == MEMBERS


def test_validation_keeps_extra_columns_and_matches_saved_order(tmp_path, monkeypatch):
    rows = pd.DataFrame(
        {
            "day": [2, 1, 2, 4],
            "search_id": ["q", "past", "q", "inactive"],
            "item_id": ["b", "c", "a", "d"],
            "target": [3, 1, 0, 0],
            "pctr": [0.2, 0.1, 0.4, 0.3],
        }
    )
    keys = pd.util.hash_pandas_object(rows.iloc[[2, 0]][ranking.ID], index=False).to_numpy()
    monkeypatch.setattr(ranking, "MODEL", tmp_path)
    np.savez(
        tmp_path / "validation.npz",
        keys=hashlib.sha256(keys.tobytes()).hexdigest(),
        position=[2, 1],
    )
    valid = ranking.validation_rows(rows)
    assert valid.pctr.tolist() == [0.4, 0.2]
    assert valid["rank"].tolist() == [2, 1]
    with pytest.raises(ValueError, match="Validation key mismatch"):
        ranking.validation_rows(rows.iloc[1:])


def test_search_metrics_use_linear_gain_and_ignore_zero_positions():
    rows = pd.DataFrame(
        {
            "day": [2] * 11 + [3, 3],
            "search_id": ["a"] * 11 + ["b", "b"],
            "target": [3, 1] + [0] * 9 + [1, 3],
        }
    )
    got = ranking.search_metrics(rows, [0, *range(1, 11), 2, 1])
    assert got.hits.tolist() == [0, 1]
    assert got.ndcg.tolist() == pytest.approx([1 / (3 + 1 / np.log2(3)), 1.0])
    with pytest.raises(ValueError, match="positions"):
        ranking.search_metrics(rows, [-1] * len(rows))


def test_export_breaks_ties_by_item_id_and_limits_each_search(tmp_path, monkeypatch):
    ids = pd.DataFrame(
        {
            "day": 8,
            "search_id": ["b", "b"] + ["a"] * 11,
            "item_id": ["y", "x"] + list("kjihgfedcba"),
        }
    )
    ids.to_csv(tmp_path / "test.csv", index=False)
    monkeypatch.setattr(ranking, "DATA", tmp_path)
    scores = np.array([3, 1, 2] + [1] * 10)
    ranking.export(ids, scores, tmp_path)

    packet = tmp_path / "submission-top10.txt"
    header, _, encoded = packet.read_text(encoding="ascii").splitlines()
    assert header == "BOOTCAMP-TOP10-1"
    # Search a keeps k followed by a–i. Search b ranks y ahead of x.
    assert zlib.decompress(base64.b64decode(encoded)) == bytes([10, *range(9), 1, 0])
    with pytest.raises(ValueError, match="Different packet"):
        ranking.export(ids, -scores, tmp_path)


def test_refit_export_compares_with_original_submission(tmp_path, monkeypatch):
    original = tmp_path / "submission"
    refit = original / "refit"
    monkeypatch.setattr(ranking, "DATA", tmp_path)
    monkeypatch.setattr(ranking, "SUBMISSION", original)
    monkeypatch.setattr(ranking, "MODEL", tmp_path / "models")
    ids = pd.DataFrame({"day": 8, "search_id": "q", "item_id": ["a", "b"]})
    ids.to_csv(tmp_path / "test.csv", index=False)
    scores = np.array([0.1, 0.9])
    ranking.export(ids, scores, original)
    packet = (original / "submission-top10.txt").read_bytes()

    with pytest.raises(ValueError, match="Top ten differs"):
        ranking.export(ids, -scores, refit, verify=True)
    assert not refit.exists()
    ranking.export(ids, scores, refit, verify=True)
    assert (refit / "submission-top10.txt").read_bytes() == packet
    assert (original / "submission-top10.txt").read_bytes() == packet
    assert not ranking.MODEL.exists()


def test_train_verifies_new_bundle_without_overwriting_reference(monkeypatch):
    calls = []
    monkeypatch.setattr("main.train", lambda: calls.append("train"))
    monkeypatch.setattr("main.predict", lambda folder, verify: calls.append((folder, verify)))
    main(["train"])
    main(["--refit"])
    main([])
    assert calls == ["train", (MODEL / "refit", True), (MODEL / "refit", False), (MODEL, False)]

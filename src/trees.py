"""Fit and prune the two tree rankers."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import catboost as cb
import numpy as np
import pandas as pd
import xgboost as xgb

from . import ID


CATEGORIES = ("category", "location_id")
CAT_DROP = ("title_length", "no_shared_number", "title_symbols")
XGB_DROP = ("query_char3_coverage", "e5_cosine_gap")
ANCHORS = ("user_known", "user_history_present", "search_size", "pctr_percentile")


def _score_cat(model, rows):
    anchor = model.get_metadata().get("fixed_ctr_anchor")
    if anchor and not rows[anchor].between(0, 2**32).fillna(False).all():
        raise ValueError(f"Invalid fixed CTR anchor: {anchor}")
    return model.predict(rows[model.feature_names_], thread_count=4)


def _as_json(model):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.json"
        model.save_model(str(path), format="json")
        return json.loads(path.read_text(encoding="utf-8"))


def _rewrite_ctrs(obj, index, constants):
    # CatBoost hashes each projection's predicate bits in order. Preserve this
    # exact bit stream with out-of-range thresholds on an existing bounded column.
    # Distinct thresholds keep distinct lookup tables even for equal constant bits.
    info = obj["features_info"]
    kept = {f["feature_id"]: f for f in info["float_features"]}
    anchor = next((kept[c] for c in ANCHORS if c in kept), None)
    sentinels, identifiers = {}, {}
    for ctr in info["ctrs"]:
        for elem in ctr["elements"]:
            old = elem.get("float_feature_index")
            if old in constants:
                if anchor is None:
                    raise ValueError(f"Fixed CTRs require one retained column from {ANCHORS}")
                b = elem["border"]
                sign = -1 if constants[old] > np.float32(b) else 1
                border = sentinels.setdefault((old, b), sign * (1024 + len(sentinels)) * 2**24)
                elem.update(float_feature_index=anchor["feature_index"], border=border)
            elif old is not None:
                elem["float_feature_index"] = index[old]
        key = json.dumps(
            dict(identifier=ctr["elements"], type=ctr["ctr_type"]),
            separators=(",", ":"),
        )
        identifiers[ctr["identifier"]] = key
        ctr["identifier"] = key
    if len(set(identifiers.values())) != len(identifiers):
        raise ValueError("CTR identifier collision")
    obj["ctr_data"] = {identifiers[key]: v for key, v in obj["ctr_data"].items()}
    if sentinels:
        anchor["borders"] = sorted(anchor["borders"] + list(sentinels.values()))
        obj["model_info"]["fixed_ctr_anchor"] = anchor["feature_id"]


def _prune_cat(model, fixed):
    """Keep exactly the reachable leaves of each oblivious tree, in bit-index order."""
    obj = _as_json(model)
    info = obj["features_info"]
    blocked = set(fixed) - {f["feature_id"] for f in info["float_features"]}
    if blocked:
        raise ValueError(f"Unknown or categorical feature: {sorted(blocked)}")
    if not all(np.isfinite(np.float32(x)) for x in fixed.values()):
        raise ValueError("Non-finite fixed feature")
    flat = {c: i for i, c in enumerate(c for c in model.feature_names_ if c not in fixed)}
    floats, index, constants = [], {}, {}
    n_original = sum(len(f["borders"]) for f in info["float_features"])
    for feature in info["float_features"]:
        old, name = feature["feature_index"], feature["feature_id"]
        if name in fixed:
            constants[old] = np.float32(fixed[name])
            continue
        index[old] = len(floats)
        feature.update(feature_index=index[old], flat_feature_index=flat[name])
        floats.append(feature)
    info["float_features"] = floats
    for feature in info["categorical_features"]:
        feature["flat_feature_index"] = flat[feature["feature_id"]]

    # Binary split indices first enumerate float borders, then all CTR borders.
    _rewrite_ctrs(obj, index, constants)
    borders = [(i, b) for i, f in enumerate(floats) for b in f["borders"]]
    remap = {pair: j for j, pair in enumerate(borders)}

    original = model.get_leaf_values()
    offset, leaves = 0, []
    for tree in obj["oblivious_trees"]:
        splits = []
        width = len(tree["leaf_values"])
        ids = np.arange(width)
        for bit, split in enumerate(tree["splits"]):
            old = split.get("float_feature_index")
            if old in constants:
                right = constants[old] > np.float32(split["border"])
                ids = ids[((ids >> bit) & 1) == right]
                continue
            if old is not None:
                split["float_feature_index"] = index[old]
                split["split_index"] = remap[index[old], split["border"]]
            elif split["split_type"] == "OnlineCtr":
                split["split_index"] += len(borders) - n_original
            else:
                raise ValueError(f"Unexpected split type: {split['split_type']}")
            splits.append(split)
        leaves.append(original[offset + ids])
        offset += width
        tree["splits"] = splits
        tree["leaf_values"] = leaves[-1].tolist()
        tree["leaf_weights"] = [tree["leaf_weights"][i] for i in ids]
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "reduced.json"
        path.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
        reduced = cb.CatBoost().load_model(str(path), format="json")
    # The JSON round-trip rounds some float64 leaves. Restore the exact binary values.
    reduced.set_leaf_values(np.concatenate(leaves))
    # CatBoost synthesizes an empty, invalid params string on JSON import of a sum.
    if reduced.get_metadata().get("params") == "":
        del reduced.get_metadata()["params"]
    if reduced.feature_names_ != list(flat):
        raise ValueError("Unexpected reduced feature order")
    return reduced


def _load_xgb(blob, spec):
    model = xgb.Booster(model_file=bytearray(blob))
    model.set_param({"nthread": 4, "device": "cpu"})
    types = dict(zip(model.feature_names, model.feature_types))
    if (
        model.feature_names != spec["feature_names"]
        or model.num_boosted_rounds() != spec["trees"]
        or {k for k, t in types.items() if t == "c"} != set(spec["category_levels"])
    ):
        raise ValueError("Incompatible XGBoost model and input schema")
    return model


def _xgb_matrix(rows, spec):
    # These boosters use explicit numeric category codes. Unseen levels are missing.
    x = rows[spec["feature_names"]].copy(deep=False)
    for key, levels in spec["category_levels"].items():
        label = pd.Categorical(x[key].astype("string"), categories=levels)
        x[key] = np.where(label.codes >= 0, label.codes, np.nan)
    return np.ascontiguousarray(x.to_numpy(dtype=np.float32, na_value=np.nan))


def _predict(model, matrix):
    scores = model.inplace_predict(matrix, validate_features=False)
    if scores.shape != (len(matrix),) or not np.isfinite(scores).all():
        raise ValueError("Invalid XGBoost prediction")
    return scores


def _score_xgb(rows, blob, spec):
    """Return one raw, unstandardized rank score per row in caller order."""
    return _predict(_load_xgb(blob, spec), _xgb_matrix(rows, spec))


def _indices(names, drop):
    if len(set(drop)) != len(drop) or set(drop).difference(names):
        raise ValueError(f"Invalid or duplicate XGBoost input in {drop}")
    return [names.index(k) for k in drop]


def _collapse(tree, mapping):
    """Rebuild reachable nodes in sibling pairs after substituting missing inputs."""
    left, right = tree["left_children"], tree["right_children"]
    indices = tree["split_indices"]

    def follow(node):
        while left[node] != -1 and indices[node] not in mapping:
            node = left[node] if tree["default_left"][node] else right[node]
        return node

    # XGBoost stores the root parent as INT32_MAX. Both children of each
    # internal node must be adjacent even if one of them replaces a subtree.
    out = {
        "id": tree["id"],
        "parents": [2147483647],
        "left_children": [],
        "right_children": [],
        "split_indices": [],
        "categories": [],
        "categories_nodes": [],
        "categories_segments": [],
        "categories_sizes": [],
    }
    categorical = {
        node: tree["categories"][start : start + size]
        for node, start, size in zip(
            tree["categories_nodes"],
            tree["categories_segments"],
            tree["categories_sizes"],
        )
    }
    nodes = [follow(0)]
    for i, old in enumerate(nodes):
        leaf = left[old] == -1
        out["split_indices"].append(0 if leaf else mapping[indices[old]])
        out["left_children"].append(-1 if leaf else len(nodes))
        out["right_children"].append(-1 if leaf else len(nodes) + 1)
        if not leaf:
            nodes.extend((follow(left[old]), follow(right[old])))
            out["parents"].extend((i, i))
        if old in categorical:
            cats = categorical[old]
            out["categories_nodes"].append(i)
            out["categories_segments"].append(len(out["categories"]))
            out["categories_sizes"].append(len(cats))
            out["categories"].extend(cats)
    for key in (
        "base_weights",
        "default_left",
        "loss_changes",
        "split_conditions",
        "split_type",
        "sum_hessian",
    ):
        out[key] = [tree[key][node] for node in nodes]
    out["tree_param"] = dict(
        tree["tree_param"],
        num_nodes=str(len(nodes)),
        num_feature=str(len(mapping)),
        num_deleted="0",
    )
    if set(out) != set(tree):
        raise ValueError("Unsupported XGBoost tree layout")
    return out


def _prune_xgb(blob, spec, drop):
    """Reproduce missing-column screening with a physically narrower native UBJ."""
    booster = _load_xgb(blob, spec)
    names = spec["feature_names"]
    removed = set(_indices(names, drop))
    if not removed:
        return bytes(blob), dict(spec)
    if len(removed) == len(names):
        raise ValueError("At least one XGBoost input is required")
    keep = [i for i in range(len(names)) if i not in removed]
    mapping = {old: new for new, old in enumerate(keep)}
    doc = json.loads(booster.save_raw(raw_format="json"))
    learner = doc["learner"]
    model = learner["gradient_booster"]["model"]
    if any(model.get("cats", {}).values()):
        raise ValueError("Expected external category vocabularies")
    model["trees"] = [_collapse(t, mapping) for t in model["trees"]]
    learner["learner_model_param"]["num_feature"] = str(len(keep))
    for key in ("feature_names", "feature_types"):
        learner[key] = [learner[key][i] for i in keep]
    levels = {k: v for k, v in spec["category_levels"].items() if k not in drop}
    reduced = dict(
        spec,
        feature_names=learner["feature_names"],
        category_levels=levels,
        removed_as_missing=list(drop),
        original_sha256=hashlib.sha256(blob).hexdigest(),
    )
    reduced.pop("signature", None)
    packed = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    result = bytes(_load_xgb(packed, reduced).save_raw(raw_format="ubj"))
    reduced["sha256"] = hashlib.sha256(result).hexdigest()
    return result, reduced


def _cat_bytes(model, rows, check):
    # Tree branches follow the training median for removed numeric inputs.
    fixed = {name: float(rows[name].median()) for name in CAT_DROP}
    expected = _score_cat(model, check.assign(**fixed))
    for index, borders in model.get_borders().items():
        if not borders:
            fixed.setdefault(model.feature_names_[index], 0.0)
    reduced = _prune_cat(model, fixed)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "catboost.cbm"
        reduced.save_model(str(path))
        blob = path.read_bytes()
    restored = cb.CatBoost().load_model(blob=blob)
    np.testing.assert_array_equal(_score_cat(restored, check), expected)
    return blob


def _fit_cat(rows, check, names, sizes):
    pool = cb.Pool(
        rows[names],
        label=rows.target.to_numpy(),
        group_id=np.repeat(np.arange(len(sizes)), sizes),
        cat_features=list(CATEGORIES),
    )
    models = []
    for seed in (42, 123, 777):
        print(f"CatBoost seed {seed}", flush=True)
        model = cb.CatBoostRanker(
            loss_function="YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=3",
            eval_metric="NDCG:top=10;type=Base;denominator=LogPosition",
            iterations=640,
            depth=6,
            learning_rate=0.07,
            random_seed=seed,
            l2_leaf_reg=3.0,
            bootstrap_type="No",
            thread_count=5,
            task_type="CPU",
            allow_writing_files=False,
        )
        models.append(model.fit(pool, verbose=False))
    merged = cb.sum_models(
        models, weights=[1 / 3] * 3, ctr_merge_policy="IntersectingCountersAverage"
    )
    expected = np.mean([_score_cat(model, check) for model in models], axis=0)
    np.testing.assert_allclose(_score_cat(merged, check), expected, atol=1e-10, rtol=0)
    return _cat_bytes(merged, rows, check)


def _fit_xgb(rows, check, names, sizes):
    # Keep the vocabulary external so unknown categories follow the missing path.
    x = rows[names].copy(deep=False)
    levels = {}
    for key in CATEGORIES:
        levels[key] = sorted(x[key].dropna().astype(str).unique().tolist())
        x[key] = pd.Categorical(x[key].astype("string"), categories=levels[key])
    print("XGBoost", flush=True)
    model = xgb.XGBRanker(
        objective="rank:ndcg",
        eval_metric="ndcg@20",
        ndcg_exp_gain=False,
        lambdarank_pair_method="topk",
        lambdarank_num_pair_per_sample=22,
        n_estimators=40,
        tree_method="hist",
        device="cpu",
        enable_categorical=True,
        random_state=42,
        n_jobs=5,
        learning_rate=0.06,
        max_depth=4,
        min_child_weight=8,
        reg_lambda=8.0,
    )
    model.fit(x, rows.target.to_numpy(), group=sizes, verbose=False)
    # Slicing strips XGBoost's internal category recoder, matching the original checkpoint.
    booster = model.get_booster()[:40]
    blob = bytes(booster.save_raw(raw_format="ubj"))
    spec = dict(trees=40, feature_names=names, category_levels=levels)
    used = booster.get_score(importance_type="weight")
    drop = [*XGB_DROP, *(c for c in names if c not in used and c not in XGB_DROP)]
    expected = _score_xgb(check.assign(**dict.fromkeys(XGB_DROP, np.nan)), blob, spec)
    trimmed, schema = _prune_xgb(blob, spec, drop)
    np.testing.assert_array_equal(_score_xgb(check, trimmed, schema), expected)
    return trimmed, schema


def train(rows, check, sizes):
    """Fit on complete training searches and verify both serialized models on check."""
    names = [name for name in rows if name not in ID and name != "target"]
    if len(names) != 56 or names[48] != "title_length" or names[-1] != "title_style":
        raise ValueError("Expected the 56 canonical features in training order")
    if not rows.target.isin([0, 1, 3]).all():
        raise ValueError("Invalid training labels")
    if rows.day.max() + 2 > check.day.min() or rows.search_id.isin(check.search_id).any():
        raise ValueError("Invalid temporal split")
    cat = _fit_cat(rows, check, names, sizes)
    xgb_blob, spec = _fit_xgb(rows, check, names[:48], sizes)
    return cat, xgb_blob, spec


def predict(rows, weights, spec):
    """Return CatBoost and XGBoost margins aligned with the candidate table."""
    cat = cb.CatBoost().load_model(blob=weights["catboost.cbm"])
    blob = weights["relative.ubj"]
    if hashlib.sha256(blob).hexdigest() != spec["sha256"]:
        raise ValueError("XGBoost weights do not match the stored schema")
    return _score_cat(cat, rows), _score_xgb(rows, blob, spec)

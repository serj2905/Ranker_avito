"""Train, evaluate and run the search ranking ensemble."""

import argparse
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from src import ID, MODEL, SUBMISSION, dataset, ranking

REFIT = MODEL / "refit"
SEEDS = (42, 123)
MEMBERS = {"catboost.cbm", "relative.ubj", "rf_123.pt", *(f"set_{s}.pt" for s in SEEDS)}


def load_bundle(folder):
    """Read the selected models without extracting checkpoints to disk."""
    with ZipFile(folder / "five.zip") as bundle:
        if set(bundle.namelist()) != MEMBERS | {"config.json"}:
            raise ValueError("Expected five rankers and their configuration")
        config = json.loads(bundle.read("config.json"))
        weights = {name: bundle.read(name) for name in MEMBERS}
    if (
        config["tree_variant"] != "cut_097"
        or config["features"] != dataset.TEST_DIGEST
        or tuple(config["seeds"]) != SEEDS
        or config["rf_seed"] != 123
    ):
        raise ValueError("Unexpected ensemble configuration")
    return config, weights


def train():
    """Train on days 0–4 and save the reduced ensemble separately from the reference."""
    from src import set_ranker, rankformer, trees
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Training the ensemble requires CUDA")
    rows, sizes = dataset.load("train")
    test, _ = dataset.load("test")
    cat, xgb, tree_spec = trees.train(rows, test, sizes)
    del test

    weights = {"catboost.cbm": cat, "relative.ubj": xgb}
    target = rows.target.to_numpy()
    features = dataset.set_inputs(rows)[0]
    del rows
    for seed in SEEDS:
        print(f"Training SetRanker, seed {seed}", flush=True)
        weights[f"set_{seed}.pt"] = set_ranker.fit(features, target, sizes, seed)
    del features

    print(f"Training RankFormer, seed {rankformer.SEED}", flush=True)
    weights["rf_123.pt"], rf_spec = rankformer.fit()
    config = dict(
        xgb=tree_spec,
        rf=rf_spec,
        drop=set_ranker.DROP,
        drop_rf=rankformer.DROP,
        seeds=SEEDS,
        rf_seed=rankformer.SEED,
        tree_variant="cut_097",
        features=dataset.TEST_DIGEST,
        **json.loads((MODEL / "checks.json").read_text(encoding="utf-8")),
    )
    REFIT.mkdir(exist_ok=True)
    temp = REFIT / "five.tmp"
    with ZipFile(temp, "w", compression=ZIP_DEFLATED) as bundle:
        bundle.writestr("config.json", json.dumps(config, allow_nan=False))
        for name, blob in weights.items():
            bundle.writestr(name, blob)
    temp.replace(REFIT / "five.zip")


def predict(folder=MODEL, *, verify=False):
    """Score each complete search and produce the packed test submission."""
    from src import set_ranker, rankformer, trees

    config, weights = load_bundle(folder)
    if config["drop"] != set_ranker.DROP or config["drop_rf"] != rankformer.DROP:
        raise ValueError("Unexpected neural input schema")
    rows, sizes = dataset.load("test")
    ids = rows[ID]
    cat, xgb = trees.predict(rows, weights, config["xgb"])
    features, texts = dataset.set_inputs(rows)
    del rows
    features = features.drop(columns=config["drop"])
    predictions = [set_ranker.predict(features, sizes, weights[f"set_{seed}.pt"]) for seed in SEEDS]
    sets = np.mean(predictions, axis=0, dtype=np.float64)
    del features

    rf = rankformer.predict(ids, weights["rf_123.pt"], config["rf"])
    scores = ranking.combine(ids, texts, cat, xgb, sets, rf, config["cache"])
    if verify:
        ranking.verify(ids, scores, config["reference"])
    out = SUBMISSION / "refit" if folder == REFIT else SUBMISSION
    ranking.export(ids, scores, out, verify=verify)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=["predict", "verify", "evaluate", "prepare", "train"],
        default="predict",
        nargs="?",
        help="default: predict",
    )
    parser.add_argument("--refit", action="store_true", help="use the latest retrained weights")
    args = parser.parse_args(argv)
    if args.refit and args.action not in ("predict", "verify"):
        parser.error("--refit applies only to predict and verify")
    if args.action == "prepare":
        dataset.prepare()
    elif args.action == "evaluate":
        ranking.evaluate()
    elif args.action == "train":
        train()
        predict(REFIT, verify=True)
    else:
        predict(REFIT if args.refit else MODEL, verify=args.action == "verify")


if __name__ == "__main__":
    main()

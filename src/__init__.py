"""Shared paths and candidate keys for the ranking dataset."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "raw"
FEATURES = ROOT / "data" / "features"
EMBEDDINGS = FEATURES / "embeddings"
SLATES = FEATURES / "slates"
MODEL = ROOT / "models"
SUBMISSION = ROOT / "submission"

KEYS = ["search_id", "item_id"]
ID = ["day", *KEYS]
TRAIN_DAYS = range(5)
TEST_DAYS = range(8, 13)

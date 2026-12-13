"""Literal text and BM25 features for trees, plus intent matching for SetRanker."""

import math
import re
from collections import Counter, namedtuple
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import EMBEDDINGS, ID, KEYS, SLATES

QUERIES = EMBEDDINGS / "queries.parquet"
WORDS = re.compile(r"[a-zа-я0-9]+")
DIGITS = re.compile(r"\d+")
NEW = r"\bнов(?:ый|ая|ое|ые|ого|ой|ых|ому|ым|ыми|ую|ом)\b"


def _string(value):
    return value if isinstance(value, str) else ""


def _tokens(text):
    return WORDS.findall(_string(text).lower().replace("ё", "е"))


def _documents(rows):
    """Yield the latest nonempty token list for each identified item."""
    item = rows.item_id
    repeated = item.duplicated(keep=False)
    for title in rows.loc[item.notna() & ~repeated, "title"]:
        if tokens := _tokens(title):
            yield tokens

    # Only duplicates need sorting. Break same-day ties by search, then title.
    duplicates = rows.loc[item.notna() & repeated, [*ID, "title"]].sort_values(
        ["day", "search_id", "title"], ascending=False
    )
    seen = set()
    for item_id, title in zip(duplicates.item_id, duplicates.title):
        if item_id not in seen and (tokens := _tokens(title)):
            seen.add(item_id)
            yield tokens


@dataclass
class TitleBM25:
    """Corpus statistics fitted on all train impressions, including inactive searches."""

    n_documents: int
    avgdl: float
    idf: dict
    k1: float
    b: float

    @classmethod
    def fit(cls, rows, k1=1.2, b=0.75):
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires finite k1 > 0 and 0 <= b <= 1")
        if rows.day.hasnans or rows.search_id.hasnans:
            raise ValueError("Missing day or search_id in the training corpus")

        frequency = Counter()
        n = length = 0
        for tokens in _documents(rows):
            frequency.update(set(tokens))
            n += 1
            length += len(tokens)
        idf = {
            term: math.log1p((n - count + 0.5) / (count + 0.5)) for term, count in frequency.items()
        }
        return cls(n, length / n if n else 0.0, idf, k1, b)

    def transform(self, rows, include_rank=True):
        """Score each distinct query term once, preserving its original order."""

        @lru_cache(maxsize=16384)
        def weights(query):
            return tuple(
                (word, self.idf[word]) for word in dict.fromkeys(_tokens(query)) if word in self.idf
            )

        scores = np.zeros(len(rows))
        if self.n_documents:
            for i, (query, title) in enumerate(zip(rows["query"], rows.title)):
                terms = weights(_string(query))
                if not terms:
                    continue
                tokens = _tokens(title)
                norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avgdl)
                score = 0.0
                for term, weight in terms:
                    tf = tokens.count(term)
                    if tf:
                        score += weight * tf * (self.k1 + 1) / (tf + norm)
                scores[i] = score
        result = pd.DataFrame({"bm25": scores}, index=rows.index)
        if include_rank:
            result["bm25_percentile"] = result.bm25.groupby(rows.search_id, sort=False).rank(
                pct=True
            )
        return result


NUMERIC_INPUTS = [
    "pctr",
    "price",
    "item_age_days",
    "user_known",
    "user_history_present",
    "user_views_7d",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_item_hours_since_view",
    "user_logcat_view_share_7d",
    "user_logcat_hours_since_view",
    "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def _short_numbers(text):
    return {chunk for chunk in DIGITS.findall(text) if len(chunk) <= 5}


def _trigrams(text):
    return {text[i : i + 3] for i in range(len(text) - 2)}


@lru_cache(maxsize=16384)
def _literal_query(query):
    tokens = _tokens(query)
    compact = "".join(tokens)
    return set(tokens), compact, _short_numbers(query), _trigrams(compact)


def _literal_matches(rows):
    """Token, number and trigram overlap in one pass over the titles."""
    values = np.empty((len(rows), 6))
    for i, (query, title) in enumerate(zip(rows["query"], rows.title)):
        words, compact, numbers, grams = _literal_query(_string(query))
        tokens = _tokens(title)
        joined = "".join(tokens)
        title_words = set(tokens)
        title_numbers = _short_numbers(_string(title))
        hits = len(words & title_words)
        numeric_hits = len(numbers & title_numbers)
        contains = float(compact in joined) if compact else np.nan
        values[i] = (
            hits / len(words) if words else np.nan,
            hits / len(title_words) if title_words else np.nan,
            contains,
            numeric_hits / len(numbers) if numbers else np.nan,
            float(not numeric_hits) if numbers and title_numbers else np.nan,
            len(grams & _trigrams(joined)) / len(grams) if grams else contains,
        )
    return values


def text_rank_features(rows):
    """Preserve the tree input order, including price ranks between the two text blocks."""
    features = rows[NUMERIC_INPUTS].copy()
    for column in ("category", "location_id"):
        codes = rows[column].astype("Int64")
        labels = {code: str(code) for code in codes.dropna().unique()}
        features[column] = codes.map(labels).fillna("missing")

    matches = _literal_matches(rows)
    features[["query_coverage", "title_precision", "compact_query_in_title"]] = matches[:, :3]
    median = rows.user_logcat_median_view_price_7d
    price = rows.price.where(rows.price.gt(0))
    valid = rows.price.gt(0) & median.gt(0)
    gap = (rows.price - median).abs().div(median.where(valid))
    features["price_similarity"] = 1 / (1 + gap)
    groups = rows.search_id
    features["pctr_percentile"] = rows.pctr.groupby(groups, sort=False).rank(pct=True)
    features["price_percentile"] = price.groupby(groups, sort=False).rank(pct=True)
    features["search_size"] = groups.groupby(groups, sort=False).transform("size")
    features[["query_digit_coverage", "no_shared_number", "query_char3_coverage"]] = matches[:, 3:]
    return features


def title_features(rows):
    """Title style and the number of copies within the same search."""
    title = rows.title.astype("string").fillna("")
    normalized = (
        title.str.lower()
        .str.replace("ё", "е", regex=False)
        .str.replace(r"\W+", " ", regex=True)
        .str.strip()
    )
    length = title.str.len()
    symbols = title.str.count(r"[^\w ]")
    new = normalized.str.contains(NEW).astype(int)
    copies = normalized.groupby([rows.search_id, normalized], sort=False).transform("size")
    return pd.DataFrame(
        {
            "title_length": length,
            "title_symbols": symbols,
            "title_words": title.str.count(r"\w+"),
            "title_digits": title.str.count(r"\d"),
            "title_uppercase": title.str.count("[А-ЯЁA-Z]"),
            "title_new": new,
            "title_copies": copies.where(normalized.ne(""), 0),
            "title_style": length.clip(upper=50) / 30 + symbols.clip(upper=3) / 2 + new,
        },
        dtype="float32",
    )


# Intent matching normalizes aliases and splits model numbers from words.
# Literal tree inputs above intentionally keep mixed tokens such as "iphone14".
COLUMNS = [
    "intent_" + name
    for name in (
        "coverage precision rare_coverage rarest_hit first_position adjacency "
        "extra_support unique_share num_recall num_precision model_hit model_conflict "
        "unit_hit unit_conflict in_range variant_hit variant_conflict extra_variant "
        "accessory missing_accessory"
    ).split()
]
TOKEN = re.compile(r"[а-яa-z]+|[0-9]+(?:[.,][0-9]+)?")
RANGE = re.compile(r"(?<![0-9])([0-9]{2,3})\s*[-–—]\s*([0-9]{2,3})(?![0-9])")
SUFFIX = re.compile(r"(?<=[а-я]{3})(?:ого|ому|ыми|ами|ая|ые|ый|ой|ое|ий|ие|ов|ам|ах|ую|ы|а|и|у|е)$")
ACCESSORY = re.compile(
    r"\b(?:чехол|чехл\w*|пленк\w*|защитн\w* стекл\w*|кабел\w*|переходник\w*|"
    r"адаптер\w*|коробк\w*|запчаст\w*|на разбор|разборк\w*|ремонт\w*|муляж\w*)\b"
)
ALIASES = {
    "айфон": "iphone",
    "айфона": "iphone",
    "самсунг": "samsung",
    "сяоми": "xiaomi",
    "плейстейшен": "ps",
    "playstation": "ps",
    "пс": "ps",
    "найк": "nike",
    "адидас": "adidas",
    "макс": "max",
    "про": "pro",
    "плюс": "plus",
    "мини": "mini",
    "ультра": "ultra",
    "лайт": "lite",
    "х": "x",
    "р": "r",
    "с": "c",
    "а": "a",
    "гб": "gb",
    "тб": "tb",
    "мб": "mb",
    "мм": "mm",
    "см": "cm",
    "м": "m",
    "кг": "kg",
    "гр": "g",
    "г": "g",
    "вт": "w",
    "квт": "kw",
    "ач": "ah",
    "мач": "mah",
    "гц": "hz",
    "мл": "ml",
    "л": "l",
}
UNITS = {
    "mm": ("length", 1),
    "cm": ("length", 10),
    "m": ("length", 1000),
    "mb": ("memory", 1),
    "gb": ("memory", 1024),
    "tb": ("memory", 1048576),
    "g": ("mass", 1),
    "kg": ("mass", 1000),
    "w": ("power", 1),
    "kw": ("power", 1000),
    "mah": ("charge", 1),
    "ah": ("charge", 1000),
    "hz": ("freq", 1),
    "ml": ("volume", 1),
    "l": ("volume", 1000),
}
VARIANTS = {
    word: group
    for group, words in enumerate(
        (
            "pro lite ultra plus mini max slim se super ti",
            "xs s m l xl xxl xxxl",
            "лев прав",
            "передн задн",
            "мужск женск мальчик девочк",
            "зимн летн демисезонн",
            "нов бу",
        )
    )
    for word in words.split()
}
Text = namedtuple("Text", "tokens terms numbers models units ranges variants accessory")


@lru_cache(maxsize=65536)
def _word(token):
    if token[0].isdigit():
        return token.replace(",", ".")
    if token in ALIASES:
        return ALIASES[token]
    return SUFFIX.sub("", token) if not token.isascii() else token


def _parse(text):
    clean = text.lower().replace("ё", "е").replace("[скрыто]", " ").replace("б/у", "бу")
    tokens = tuple(map(_word, TOKEN.findall(clean)))
    terms = set(tokens)
    numbers, models, units, variants = set(), set(), set(), set()
    for j, word in enumerate(tokens):
        if word[0].isdigit():
            numbers.add(word)
            if j and tokens[j - 1].isalpha() and tokens[j - 1] not in UNITS:
                models.add((tokens[j - 1], word))
            if j + 1 < len(tokens) and tokens[j + 1] in UNITS:
                kind, factor = UNITS[tokens[j + 1]]
                units.add((kind, round(float(word) * factor, 5)))
        elif word in VARIANTS:
            if not (j and tokens[j - 1][0].isdigit() and word in UNITS):
                variants.add((VARIANTS[word], word))
    ranges = [(int(a), int(b)) for a, b in RANGE.findall(clean)] if numbers else []
    return Text(
        tokens,
        terms,
        numbers,
        models,
        units,
        ranges,
        variants,
        bool(ACCESSORY.search(clean)),
    )


def _match(requested, actual):
    """Only mark a conflict when the same attribute explicitly differs."""
    hit = len(requested & actual)
    conflict = any(k == other for k, _ in requested - actual for other, _ in actual)
    return hit, conflict


def _search(query, titles):
    q = _parse(query)
    items = [_parse(t) for t in titles]
    n = len(items)
    output = np.empty((n, len(COLUMNS)), np.float32)
    df = Counter(term for item in items for term in item.terms)
    weights = {w: 1 + math.log((n + 1) / (df[w] + 1)) for w in sorted(q.terms)}
    total = sum(weights.values()) or 1
    available = [df[w] for w in weights if df[w]]
    minimum = min(available, default=None)
    rare = {w for w in weights if df[w] == minimum}
    pairs = set(zip(q.tokens, q.tokens[1:]))
    sizes = [int(x) for x in q.numbers if x.isdigit() and 2 <= len(x) <= 3]
    for i, t in enumerate(items):
        hits = len(q.terms & t.terms)
        details = t.terms - q.terms
        num = len(q.numbers & t.numbers)
        match = sum(weight for term, weight in weights.items() if term in t.terms)
        first = 1 / (1 + t.tokens.index(q.tokens[0])) if q.tokens and q.tokens[0] in t.terms else 0
        adjacent = len(pairs.intersection(zip(t.tokens, t.tokens[1:]))) if pairs else 0
        within = any(lo <= x <= hi for lo, hi in t.ranges for x in sizes)
        output[i] = (
            hits / max(1, len(q.terms)),
            hits / max(1, len(t.terms)),
            match / total,
            len(rare & t.terms) / max(1, len(rare)),
            first,
            adjacent / max(1, len(pairs)),
            sum(df[w] - 1 for w in details) / max(1, (n - 1) * len(details)),
            sum(df[w] == 1 for w in details) / max(1, len(details)),
            num / max(1, len(q.numbers)),
            num / max(1, len(t.numbers)),
            *_match(q.models, t.models),
            *_match(q.units, t.units),
            within,
            *_match(q.variants, t.variants),
            len(t.variants - q.variants),
            t.accessory and not q.accessory,
            q.accessory and not t.accessory,
        )
    return output


def text_ids(rows):
    """Align the frozen query and title IDs once for text and embedding features."""
    qid = np.empty(len(rows), dtype=np.int64)
    tid = np.empty_like(qid)
    keys = rows[ID]
    if keys.isna().any().any():
        raise ValueError("Missing candidate key")
    for day, pos in rows.groupby("day", sort=False).indices.items():
        source = pd.read_parquet(
            SLATES / f"day{int(day)}.parquet", columns=ID + ["qid", "tid", "qsize"]
        )
        part = keys.iloc[pos].merge(source, on=ID, how="left", sort=False, validate="1:1")
        if (
            not np.array_equal(part.qsize, rows.search_size.iloc[pos])
            or not part.qid.ge(0).all()
            or not part.tid.ge(0).all()
        ):
            raise ValueError("Invalid text keys or incomplete search")
        qid[pos], tid[pos] = part.qid, part.tid
    return qid, tid


def load_texts(rows, ids=None):
    """Return one query and title per row. Query ID zero represents missing text."""
    if ids is None and {"query", "title"}.issubset(rows.columns):
        return rows["query"].fillna("").to_numpy(), rows.title.fillna("").to_numpy()
    qid, tid = text_ids(rows) if ids is None else ids
    queries = np.concatenate(
        ([""], pd.read_parquet(QUERIES, columns=["query"])["query"].to_numpy())
    )
    titles = pq.read_table(QUERIES.parent / "titles.parquet", columns=["title"])["title"]
    if (
        np.shape(qid) != (len(rows),)
        or np.shape(tid) != (len(rows),)
        or np.any((qid < 0) | (qid >= len(queries)))
        or np.any((tid < 0) | (tid >= len(titles)))
    ):
        raise ValueError("Text IDs outside the frozen vocabulary")
    return queries[qid], titles.take(tid).to_numpy(zero_copy_only=False)


def intent_features(rows, texts=None):
    """Match requested attributes and estimate term rarity within each complete search."""
    groups = rows.groupby("search_id", sort=False)
    if (
        rows.empty
        or rows[ID].isna().any().any()
        or rows.duplicated(KEYS).any()
        or groups.day.nunique().ne(1).any()
        or not np.array_equal(groups.day.transform("size"), rows.search_size)
    ):
        raise ValueError("Invalid or incomplete searches")
    queries, titles = load_texts(rows) if texts is None else texts
    out = np.empty((len(rows), len(COLUMNS)), np.float32)
    for pos in groups.indices.values():
        query = queries[pos[0]]
        if not (queries[pos] == query).all():
            raise ValueError("Inconsistent query within a search")
        out[pos] = _search(query, titles[pos])
    return pd.DataFrame(out, columns=COLUMNS, index=rows.index)

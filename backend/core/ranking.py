# -*- coding: utf-8 -*-
"""Search ranking: what a file's score means and how it is computed.

    score = 0.6 * keyword + 0.4 * semantic

keyword (0..1) is the IDF-weighted share of query words found in the file's
name (full credit), tags or folder names (partial credit). Words match whole,
by stem, or by prefix at reduced credit, so "rain" finds "raining" outright,
"rainbow" weakly and "train" not at all.

semantic (0..1) says how far a file stands out from the library for this query:
0.65 of the audio similarity plus 0.35 of the metadata-text similarity, each as
a z-score against a sample of the library. Raw cosines are not comparable
between queries or between the two indexes; z-scores are.

Because of the split, a file named after every query word (at least 0.6) always
beats one that merely sounds right (at most 0.4), and within files that match
equally well the semantic part decides the order.

Pure numpy: nothing here touches SQLite, Chroma or a model.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from itertools import islice
import json
import math
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

KEYWORD_WEIGHT = 0.6
SEMANTIC_WEIGHT = 0.4
SEMANTIC_AUDIO_SHARE = 0.65
SEMANTIC_TEXT_SHARE = 0.35
# A z-score at or below FLOOR earns nothing. Above it the score climbs toward 1
# without reaching it, so even the very best matches stay in order.
SEMANTIC_Z_FLOOR = 1.0
SEMANTIC_Z_SCALE = 3.0

FIELD_CREDIT = {"name": 1.0, "tags": 0.8, "folder": 0.6}
# Prefix matches catch "Explo" and "doorslam" but also "window" for "wind".
PREFIX_CREDIT = 0.6
MIN_PREFIX_LENGTH = 4
# Dictionary expansions are guesses at what a query meant, so they rank below
# anything that matched the words actually asked for.
EXPANSION_WEIGHT = 0.7

STOP_WORDS = frozenset({
    "a", "an", "the", "of", "on", "in", "with", "and", "for", "to",
    "sound", "sounds", "effect", "effects", "sfx", "音效", "声音",
})

_WORD_BOUNDARY = re.compile(
    r"(?<=[a-z])(?=[A-Z])"            # doorSlam
    r"|(?<=[A-Z])(?=[A-Z][a-z])"      # SFXDoor
    r"|(?<=[A-Za-z])(?=[0-9])"        # door01
    r"|(?<=[0-9])(?=[A-Za-z])"        # 01door
    r"|(?<=[^\x00-\x7f])(?=[A-Za-z0-9])"  # 手雷grenade
    r"|(?<=[A-Za-z0-9])(?=[^\x00-\x7f])"
)
_SEPARATOR = re.compile(r"[\W_]+")
_STEM_SUFFIXES = ("ings", "ing", "ies", "es", "ed")


def tokenize(text: Any) -> List[str]:
    """Split a name into lowercase words, keeping non-Latin runs whole."""
    spaced = _WORD_BOUNDARY.sub(" ", str(text or ""))
    return [token for token in _SEPARATOR.split(spaced.lower()) if token]


def stem(token: str) -> str:
    """Reduce plain English inflections: doors, raining, cheered, glasses."""
    for suffix in _STEM_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    if token.endswith("s") and not token.endswith("ss") and len(token) >= 4:
        return token[:-1]
    if token.endswith("e") and len(token) >= 4:
        return token[:-1]
    return token


def query_words(query: str) -> List[str]:
    """Words that count for a query; a query of only stop words keeps them."""
    words = tokenize(query)
    return list(dict.fromkeys(w for w in words if w not in STOP_WORDS)) or list(
        dict.fromkeys(words)
    )


def has_content_words(text: str) -> bool:
    """False for text made only of stop words, such as an expansion to 音效."""
    return any(word not in STOP_WORDS for word in tokenize(text))


def _tag_values(raw: Any) -> List[str]:
    """Tag text from a files.tags value: JSON text, a list or a mapping."""
    value = raw
    if isinstance(raw, str):
        if raw.strip() in ("", "[]", "{}"):
            return []
        try:
            value = json.loads(raw)
        except ValueError:
            value = raw
    if isinstance(value, Mapping):
        return [str(item) for pair in value.items() for item in pair if item]
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item]
    return [str(value)] if value else []


def _directory_of(path: Any) -> str:
    return str(path or "").replace("\\", "/").rpartition("/")[0]


def _folder_parts(directory: str) -> List[str]:
    """Folder names of a directory, without the drive."""
    parts = directory.split("/")
    if parts and parts[0].endswith(":"):
        parts = parts[1:]
    return [part for part in parts if part]


def _shared_prefix_length(folders: Iterable[Sequence[str]]) -> int:
    """How many leading folders every file shares (the library root)."""
    shared: Optional[Sequence[str]] = None
    length = 0
    for parts in folders:
        if shared is None:
            shared, length = parts, len(parts)
            continue
        limit = min(length, len(parts))
        length = next(
            (i for i in range(limit) if shared[i] != parts[i]),
            limit,
        )
        if length == 0:
            break
    return length


@dataclass(frozen=True)
class QueryVariant:
    """One way of reading a search: the words typed, or an expansion of them."""

    text: str
    weight: float = 1.0


class KeywordIndex:
    """Inverted index from words to files, in the order of ``rows``.

    A search touches a handful of posting lists instead of every file, so its
    cost follows the number of matches rather than the library size.
    """

    def __init__(self, rows: Sequence[Mapping[str, Any]]):
        self.file_ids: List[str] = [str(row["file_uuid"]) for row in rows]
        self.positions: Dict[str, int] = {
            file_id: position for position, file_id in enumerate(self.file_ids)
        }
        self.size = len(self.file_ids)
        self.durations = np.fromiter(
            (float(row["duration"] or 0.0) for row in rows), np.float64, self.size
        )
        self.sample_rates = np.fromiter(
            (int(row["sample_rate"] or 0) for row in rows), np.int64, self.size
        )
        self.channels = np.fromiter(
            (int(row["channels"] or 0) for row in rows), np.int64, self.size
        )
        self._formats: Dict[str, List[int]] = {}
        self._postings = self._build_postings(rows)
        self._vocabulary = sorted(
            {word for postings in self._postings.values() for word in postings}
        )
        self._known_words = set(self._vocabulary)
        self._by_stem: Dict[str, List[str]] = {}
        for word in self._vocabulary:
            self._by_stem.setdefault(stem(word), []).append(word)
        self._non_ascii = [word for word in self._vocabulary if not word.isascii()]

    def _build_postings(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> Dict[str, Dict[str, np.ndarray]]:
        postings: Dict[str, Dict[str, List[int]]] = {
            field: {} for field in FIELD_CREDIT
        }
        split_folders = {
            directory: _folder_parts(directory)
            for directory in {_directory_of(row["path"]) for row in rows}
        }
        # The library root is on every file, so it says nothing about any of them.
        root = _shared_prefix_length(split_folders.values())
        folder_words = {
            directory: sorted(
                {word for part in parts[root:] for word in tokenize(part)}
            )
            for directory, parts in split_folders.items()
        }
        for position, row in enumerate(rows):
            filename = str(row["filename"] or "")
            base, dot, extension = filename.rpartition(".")
            self._formats.setdefault(
                extension.lower() if dot else "", []
            ).append(position)
            for word in set(tokenize(base if dot else filename)):
                postings["name"].setdefault(word, []).append(position)
            for word in folder_words[_directory_of(row["path"])]:
                postings["folder"].setdefault(word, []).append(position)
            tags = _tag_values(row["tags"])
            if tags:
                for word in {w for tag in tags for w in tokenize(tag)}:
                    postings["tags"].setdefault(word, []).append(position)
        return {
            field: {
                word: np.asarray(positions, dtype=np.int32)
                for word, positions in words.items()
            }
            for field, words in postings.items()
        }

    def _matching_words(self, word: str) -> List[Tuple[str, float]]:
        """Indexed words matching a query word, each with its match credit."""
        credits = {match: 1.0 for match in self._by_stem.get(stem(word), ())}
        if not word.isascii():
            # No word boundaries inside a CJK run: 爆炸 is part of 手雷爆炸声.
            for candidate in self._non_ascii:
                if word in candidate:
                    credits[candidate] = 1.0
                elif len(candidate) >= 2 and candidate in word:
                    credits.setdefault(candidate, PREFIX_CREDIT)
            return list(credits.items())
        if len(word) >= MIN_PREFIX_LENGTH:
            start = bisect_left(self._vocabulary, word)
            for candidate in islice(self._vocabulary, start, None):
                if not candidate.startswith(word):
                    break
                credits.setdefault(candidate, PREFIX_CREDIT)
        for length in range(MIN_PREFIX_LENGTH, len(word)):
            prefix = word[:length]
            if prefix in self._known_words:
                credits.setdefault(prefix, PREFIX_CREDIT)
        return list(credits.items())

    def score(self, query: str) -> np.ndarray:
        """Keyword score of every file for a query, 0..1."""
        words = query_words(query)
        scores = np.zeros(self.size, dtype=np.float32)
        if not words or not self.size:
            return scores
        per_word: List[Tuple[np.ndarray, float]] = []
        for word in words:
            credit = np.zeros(self.size, dtype=np.float32)
            for match, match_credit in self._matching_words(word):
                for field, field_credit in FIELD_CREDIT.items():
                    positions = self._postings[field].get(match)
                    if positions is not None:
                        credit[positions] = np.maximum(
                            credit[positions], field_credit * match_credit
                        )
            found = int(np.count_nonzero(credit))
            per_word.append((credit, math.log((self.size + 1) / (found + 1)) + 1.0))
        total = sum(weight for _, weight in per_word)
        for credit, weight in per_word:
            scores += credit * (weight / total)
        return scores

    def allowed(self, filters: Optional[Mapping[str, Any]]) -> Optional[np.ndarray]:
        """Mask of files passing the search filters; None when unfiltered."""
        if not filters:
            return None
        mask = np.ones(self.size, dtype=bool)
        for key, condition in filters.items():
            if key == "format":
                selected = np.zeros(self.size, dtype=bool)
                selected[self._formats.get(str(condition).lower(), [])] = True
                mask &= selected
                continue
            values = {
                "duration": self.durations,
                "sample_rate": self.sample_rates,
                "channels": self.channels,
            }.get(key)
            if values is None:
                continue
            if isinstance(condition, Mapping):
                if "$gte" in condition:
                    mask &= values >= condition["$gte"]
                if "$lte" in condition:
                    mask &= values <= condition["$lte"]
            else:
                mask &= values == condition
        return mask


def keyword_candidates(scores: np.ndarray, limit: int) -> np.ndarray:
    """Positions worth scoring semantically: best keyword matches, at most limit.

    When more files tie at a keyword score than fit, an even stride through them
    avoids favouring whichever folder happened to be scanned first.
    """
    matched = np.flatnonzero(scores > 0)
    if len(matched) <= limit:
        return matched
    ordered = matched[np.argsort(-scores[matched], kind="stable")]
    cutoff = scores[ordered[limit - 1]]
    certain = ordered[scores[ordered] > cutoff]
    tied = ordered[scores[ordered] == cutoff]
    room = limit - len(certain)
    return np.concatenate(
        [certain, tied[np.linspace(0, len(tied) - 1, room).astype(np.int64)]]
    )


def z_scores(similarities: np.ndarray, sample_similarities: np.ndarray) -> np.ndarray:
    """Standard scores against the library sample; 0 when it cannot say."""
    if len(sample_similarities) < 2:
        return np.zeros_like(similarities)
    deviation = float(sample_similarities.std())
    if deviation < 1e-6:
        return np.zeros_like(similarities)
    return (similarities - float(sample_similarities.mean())) / deviation


def semantic_scores(
    audio_z: Optional[np.ndarray], text_z: Optional[np.ndarray]
) -> Optional[np.ndarray]:
    """Combine available z-scores into 0..1; None when neither index is usable."""
    if audio_z is None and text_z is None:
        return None
    if audio_z is None:
        combined = text_z
    elif text_z is None:
        combined = audio_z
    else:
        combined = SEMANTIC_AUDIO_SHARE * audio_z + SEMANTIC_TEXT_SHARE * text_z
    return 1.0 - np.exp(-np.maximum(combined - SEMANTIC_Z_FLOOR, 0.0) / SEMANTIC_Z_SCALE)


def combined_scores(keyword: np.ndarray, semantic: Optional[np.ndarray]) -> np.ndarray:
    """Final score. Without any semantic signal the keyword score stands alone."""
    if semantic is None:
        return keyword.astype(np.float32)
    return (KEYWORD_WEIGHT * keyword + SEMANTIC_WEIGHT * semantic).astype(np.float32)


def effective_weights(audio_available: bool, text_available: bool) -> Dict[str, float]:
    """Each signal's share of the score, for explaining a result."""
    if not audio_available and not text_available:
        return {"keyword": 1.0, "audio": 0.0, "text": 0.0}
    audio_share = SEMANTIC_AUDIO_SHARE if text_available else 1.0
    text_share = SEMANTIC_TEXT_SHARE if audio_available else 1.0
    return {
        "keyword": KEYWORD_WEIGHT,
        "audio": SEMANTIC_WEIGHT * audio_share if audio_available else 0.0,
        "text": SEMANTIC_WEIGHT * text_share if text_available else 0.0,
    }

from __future__ import annotations

from pathlib import Path
import sys
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core.search_engine import QueryCache
from core.searcher import SearchResult


class QueryCacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_cache_key_contains_project_filters_revision_and_fingerprint(self):
        cache = QueryCache()
        result = SearchResult(
            file_path="/one.wav",
            filename="one.wav",
            similarity=0.8,
            duration=1.0,
            format="wav",
            metadata={},
        )
        context = {
            "project_id": "p1",
            "filters": {"duration": {"$gte": 1, "$lte": 2}},
            "index_revision": 3,
            "model_fingerprint": "model-a",
        }
        await cache.set("rain", [result], 1, **context)
        self.assertIsNotNone(await cache.get("rain", **context))
        self.assertIsNone(await cache.get("rain", **{**context, "project_id": "p2"}))
        self.assertIsNone(await cache.get("rain", **{**context, "index_revision": 4}))
        self.assertIsNone(
            await cache.get("rain", **{**context, "filters": {"format": "wav"}})
        )

    async def test_nested_dict_order_does_not_change_key(self):
        cache = QueryCache()
        await cache.set(
            "impact",
            [],
            0,
            filters={"format": "wav", "duration": {"$lte": 2, "$gte": 1}},
            project_id="p1",
        )
        cached = await cache.get(
            "impact",
            project_id="p1",
            filters={"duration": {"$gte": 1, "$lte": 2}, "format": "wav"},
        )
        self.assertIsNotNone(cached)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from core import search_engine as search_engine_module
from core.search_engine import OptimizedAudioSearcher, QueryCache


DIMENSIONS = 16
QUERY_AXIS = 0
READY = {
    "audio_vector": {"ready": 1, "stale": 0},
    "text_vector": {"ready": 1, "stale": 0},
}


def unit(vector):
    return np.asarray(vector, dtype=np.float32) / np.linalg.norm(vector)


def query_vector():
    vector = np.zeros(DIMENSIONS, dtype=np.float32)
    vector[QUERY_AXIS] = 1.0
    return vector


def vector_with_similarity(similarity, seed):
    """A unit vector whose dot product with the query vector is `similarity`."""
    rest = np.random.default_rng(seed).normal(size=DIMENSIONS)
    rest[QUERY_AXIS] = 0.0
    rest /= np.linalg.norm(rest)
    vector = rest * float(np.sqrt(max(0.0, 1.0 - similarity**2)))
    vector[QUERY_AXIS] = similarity
    return vector.astype(np.float32)


class FakeCollection:
    def __init__(self, vectors=None, *, fail_get=False, fail_query=False):
        self.vectors = dict(vectors or {})
        self.fail_get = fail_get
        self.fail_query = fail_query
        self.queries = []

    def count(self):
        return len(self.vectors)

    def query(self, query_embeddings, n_results, where=None, include=None):
        if self.fail_query:
            raise RuntimeError("query offline")
        self.queries.append({"n_results": n_results, "where": where, "include": include})
        ids = list(self.vectors)
        matrix = np.stack([self.vectors[i] for i in ids]) if ids else np.zeros((0, DIMENSIONS))
        found = []
        for query in query_embeddings:
            order = np.argsort(-(matrix @ np.asarray(query, dtype=np.float32)))
            found.append([ids[i] for i in order[:n_results]])
        return {"ids": found}

    def get(self, ids=None, include=None, limit=None):
        if self.fail_get:
            raise RuntimeError("get offline")
        selected = [i for i in (ids if ids is not None else self.vectors) if i in self.vectors]
        if limit is not None:
            selected = selected[:limit]
        vectors = (
            np.stack([self.vectors[i] for i in selected])
            if selected
            else np.zeros((0, DIMENSIONS), dtype=np.float32)
        )
        return {"ids": selected, "embeddings": vectors}


class Library:
    """A small library: ordinary files, plus named files with chosen similarity."""

    def __init__(self, *, filler=60):
        self.rows = {}
        self.audio = {}
        self.text = {}
        self.signature = (1, 1, 0)
        self.artifact_counts = READY
        self.ready = None
        self.seed = 0
        for number in range(filler):
            self.add(f"S:/lib/misc/take_{number}.wav", audio=0.0, text=0.0, noise=0.03)

    def add(self, path, *, audio=None, text=None, noise=0.0, duration=1.0, tags="[]"):
        self.seed += 1
        file_id = f"id-{self.seed}"
        self.rows[file_id] = {
            "file_uuid": file_id,
            "path": path,
            "filename": path.rsplit("/", 1)[-1],
            "duration": duration,
            "sample_rate": 48000,
            "channels": 2,
            "file_size": 100,
            "tags": tags,
        }
        spread = np.random.default_rng(self.seed).normal(scale=noise) if noise else 0.0
        if audio is not None:
            self.audio[file_id] = vector_with_similarity(audio + spread, self.seed)
        if text is not None:
            self.text[file_id] = vector_with_similarity(text + spread, self.seed + 5000)
        return file_id

    def manager(self):
        manager = mock.Mock()
        manager.get_file_list_signature.side_effect = lambda _project: self.signature
        manager.get_keyword_search_rows.side_effect = lambda _project: list(self.rows.values())
        manager.get_search_result_rows.side_effect = lambda _project, ids: [
            self.rows[i] for i in ids if i in self.rows
        ]
        manager.get_artifact_counts.side_effect = lambda _project: self.artifact_counts
        manager.get_ready_artifact_ids.side_effect = lambda _project, _kind, ids: (
            set(ids) if self.ready is None else self.ready & set(ids)
        )
        return manager


class FakeEmbedder:
    fingerprint = "clap:test"

    def __init__(self):
        self.threads = []

    def text_to_embedding(self, _text):
        self.threads.append(threading.get_ident())
        return query_vector()


class TextProcessor:
    def __init__(self, expansions=None):
        self.expansions = expansions or {}

    def expand_query(self, query):
        return [query, *self.expansions.get(query, [])]


class SearchTestCase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        search_engine_module._keyword_indexes.clear()
        self.addCleanup(search_engine_module._keyword_indexes.clear)
        self.library = Library()
        self.embedder = FakeEmbedder()

    def searcher(self, *, expansions=None, text=True, audio_collection=None, text_collection=None):
        searcher = OptimizedAudioSearcher.__new__(OptimizedAudioSearcher)
        searcher.project_id = "project-one"
        searcher.index_revision = 1
        searcher.model_fingerprint = "clap:test"
        searcher.persist_directory = "/tmp/project-one"
        searcher.collection_name = "audio_embeddings"
        searcher.collection = audio_collection or FakeCollection(self.library.audio)
        searcher.needs_rebuild = False
        searcher.is_compatible_with = lambda _fingerprint: True
        searcher._query_cache = QueryCache()
        searcher._text_processor = TextProcessor(expansions)
        searcher._library_samples = {}
        searcher._configured_text_fingerprint = lambda: "text:test"

        async def embed_queries(texts):
            return [query_vector() for _ in texts]

        searcher._text_searcher = SimpleNamespace(
            needs_rebuild=not text,
            collection=text_collection or FakeCollection(self.library.text),
            collection_name="text_metadata_embeddings",
            embed_queries=embed_queries,
        )
        return searcher

    async def search(self, searcher, query="thunder", *, embedder="default", **options):
        options.setdefault("top_k", 400)
        options.setdefault("min_similarity", 0.0)
        options.setdefault("use_cache", False)
        chosen = self.embedder if embedder == "default" else embedder
        with (
            mock.patch.object(search_engine_module, "peek_embedder", return_value=chosen),
            mock.patch.object(
                search_engine_module, "get_embedder_fingerprint", return_value="clap:test"
            ),
            mock.patch.object(search_engine_module, "get_collection_revision", return_value=0),
            mock.patch("core.database.get_db_manager", return_value=self.manager_for_test()),
        ):
            return await searcher.search_async(query, **options)

    def manager_for_test(self):
        if not hasattr(self, "_manager"):
            self._manager = self.library.manager()
        return self._manager

    @staticmethod
    def names(results):
        return [result.filename for result in results]


class RankingBehaviourTests(SearchTestCase):
    async def test_a_named_file_beats_one_that_only_sounds_right(self):
        self.library.add("S:/lib/a/Thunder_Quiet.wav", audio=0.0, text=0.0)
        self.library.add("S:/lib/a/Storm_Take.wav", audio=0.9, text=0.9)
        results, _ = await self.search(self.searcher())
        self.assertEqual(results[0].filename, "Thunder_Quiet.wav")
        self.assertEqual(results[1].filename, "Storm_Take.wav")

    async def test_files_with_the_same_name_match_are_ordered_by_sound(self):
        self.library.add("S:/lib/a/Thunder_Faint.wav", audio=0.1, text=0.1)
        self.library.add("S:/lib/a/Thunder_Exact.wav", audio=0.7, text=0.7)
        self.library.add("S:/lib/a/Thunder_Close.wav", audio=0.4, text=0.4)
        results, _ = await self.search(self.searcher())
        self.assertEqual(
            self.names(results[:3]),
            ["Thunder_Exact.wav", "Thunder_Close.wav", "Thunder_Faint.wav"],
        )

    async def test_sound_decides_more_than_text_among_equal_names(self):
        self.library.add("S:/lib/a/Thunder_Sound.wav", audio=0.7, text=0.0)
        self.library.add("S:/lib/a/Thunder_Text.wav", audio=0.0, text=0.7)
        results, _ = await self.search(self.searcher())
        self.assertEqual(results[0].filename, "Thunder_Sound.wav")

    async def test_files_with_no_matching_name_are_still_found_by_sound(self):
        self.library.add("S:/lib/a/Sound_0096.mp3", audio=0.9, text=0.9)
        results, _ = await self.search(self.searcher(), "wheelbarrow", min_similarity=0.15)
        self.assertEqual(self.names(results), ["Sound_0096.mp3"])
        self.assertEqual(results[0].metadata["keyword_score"], 0.0)
        self.assertGreater(results[0].metadata["semantic_score"], 0.0)

    async def test_threshold_hides_files_near_the_library_average(self):
        self.library.add("S:/lib/a/Thunder.wav", audio=0.0, text=0.0)
        results, stats = await self.search(self.searcher(), min_similarity=0.15)
        self.assertEqual(self.names(results), ["Thunder.wav"])
        self.assertEqual(stats["total_found"], 1)

    async def test_substrings_do_not_count_as_matches(self):
        self.library.add("S:/lib/a/train_pass.wav", audio=0.0, text=0.0)
        self.library.add("S:/lib/a/Rain.wav", audio=0.0, text=0.0)
        results, _ = await self.search(self.searcher(), "rain", min_similarity=0.15)
        self.assertEqual(self.names(results), ["Rain.wav"])

    async def test_folder_names_count_for_less_than_file_names(self):
        self.library.add("S:/lib/Thunder/take_a.wav", audio=0.0, text=0.0)
        self.library.add("S:/lib/a/Thunder.wav", audio=0.0, text=0.0)
        results, _ = await self.search(self.searcher(), min_similarity=0.15)
        self.assertEqual(self.names(results), ["Thunder.wav", "take_a.wav"])

    async def test_score_parts_are_reported(self):
        self.library.add("S:/lib/a/Thunder.wav", audio=0.5, text=0.25)
        results, stats = await self.search(self.searcher())
        metadata = results[0].metadata
        self.assertEqual(metadata["keyword_score"], 1.0)
        self.assertAlmostEqual(metadata["audio_score"], 0.5, places=4)
        self.assertAlmostEqual(metadata["text_score"], 0.25, places=4)
        self.assertEqual(metadata["matched_query"], "thunder")
        self.assertEqual(metadata["score_weights"], stats["weights"])
        self.assertAlmostEqual(stats["weights"]["keyword"], 0.6)
        self.assertAlmostEqual(stats["weights"]["audio"], 0.26)
        self.assertAlmostEqual(stats["weights"]["text"], 0.14)

    async def test_result_fields_come_from_the_database(self):
        file_id = self.library.add("S:/lib/a/Thunder.WAV", audio=0.5, text=0.5, duration=3.5)
        results, _ = await self.search(self.searcher())
        result = results[0]
        self.assertEqual(result.file_path, "S:/lib/a/Thunder.WAV")
        self.assertEqual(result.duration, 3.5)
        self.assertEqual(result.format, "wav")
        self.assertEqual(result.metadata["file_id"], file_id)
        self.assertEqual(result.metadata["size"], 100)
        self.assertEqual(result.metadata["sample_rate"], 48000)
        self.assertEqual(result.metadata["channels"], 2)


class QueryVariantTests(SearchTestCase):
    async def test_any_alternative_wording_can_match_in_full(self):
        self.library.add("S:/lib/a/Grenade_Blast.wav", audio=0.0, text=0.0)
        self.library.add("S:/lib/a/Hail.wav", audio=0.0, text=0.0)
        results, _ = await self.search(
            self.searcher(),
            "grenade explosion",
            alternatives=["grenade blast"],
            min_similarity=0.15,
        )
        self.assertEqual(self.names(results), ["Grenade_Blast.wav"])
        self.assertEqual(results[0].metadata["keyword_score"], 1.0)
        self.assertEqual(results[0].metadata["matched_query"], "grenade blast")

    async def test_dictionary_expansions_rank_below_the_words_asked_for(self):
        self.library.add("S:/lib/a/爆炸.wav", audio=0.0, text=0.0)
        self.library.add("S:/lib/a/Shockwave.wav", audio=0.0, text=0.0)
        results, stats = await self.search(
            self.searcher(expansions={"爆炸": ["shockwave"]}), "爆炸", min_similarity=0.15
        )
        self.assertEqual(self.names(results), ["爆炸.wav", "Shockwave.wav"])
        self.assertAlmostEqual(results[0].similarity, 0.6, places=4)
        self.assertAlmostEqual(results[1].similarity, 0.42, places=4)
        self.assertTrue(stats["query_expansion"])
        self.assertEqual(stats["expanded_queries"], ["爆炸", "shockwave"])

    async def test_expansions_of_only_stop_words_are_dropped(self):
        results, stats = await self.search(
            self.searcher(expansions={"恐怖": ["音效", "sound"]}), "恐怖"
        )
        self.assertFalse(stats["query_expansion"])

    async def test_alternatives_are_part_of_the_cache_key(self):
        self.library.add("S:/lib/a/Grenade_Blast.wav", audio=0.0, text=0.0)
        searcher = self.searcher()
        first, _ = await self.search(
            searcher, "wheelbarrow", min_similarity=0.15, use_cache=True
        )
        second, stats = await self.search(
            searcher,
            "wheelbarrow",
            alternatives=["grenade blast"],
            min_similarity=0.15,
            use_cache=True,
        )
        self.assertFalse(stats["cache_hit"])
        self.assertEqual(self.names(first), [])
        self.assertEqual(self.names(second), ["Grenade_Blast.wav"])


class PagingAndFilterTests(SearchTestCase):
    async def test_pages_do_not_overlap_and_total_counts_everything(self):
        for number in range(10):
            self.library.add(f"S:/lib/a/Thunder_{number}.wav", audio=number / 20, text=0.0)
        searcher = self.searcher()
        first, stats = await self.search(searcher, top_k=4, min_similarity=0.15)
        second, _ = await self.search(searcher, top_k=4, offset=4, min_similarity=0.15)
        self.assertEqual(stats["total_found"], 10)
        self.assertEqual(stats["returned"], 4)
        self.assertEqual(len(set(self.names(first)) | set(self.names(second))), 8)

    async def test_filters_apply_to_keyword_and_vector_matches(self):
        self.library.add("S:/lib/a/Thunder_Long.wav", audio=0.0, text=0.0, duration=9.0)
        self.library.add("S:/lib/a/Thunder_Short.wav", audio=0.0, text=0.0, duration=1.0)
        self.library.add("S:/lib/a/Storm_Short.wav", audio=0.9, text=0.9, duration=1.0)
        audio = FakeCollection(self.library.audio)
        results, _ = await self.search(
            self.searcher(audio_collection=audio),
            filters={"duration": {"$gte": 5}},
            min_similarity=0.15,
        )
        self.assertEqual(self.names(results), ["Thunder_Long.wav"])
        self.assertEqual(audio.queries[0]["where"], {"duration": {"$gte": 5}})

    async def test_a_file_removed_after_indexing_is_left_out(self):
        file_id = self.library.add("S:/lib/a/Thunder_Gone.wav", audio=0.0, text=0.0)
        self.library.add("S:/lib/a/Thunder_Here.wav", audio=0.0, text=0.0)
        searcher = self.searcher()
        await self.search(searcher)
        del self.library.rows[file_id]
        results, _ = await self.search(searcher, min_similarity=0.15)
        self.assertEqual(self.names(results), ["Thunder_Here.wav"])

    async def test_vector_hits_unknown_to_the_database_are_ignored(self):
        self.library.audio["ghost"] = vector_with_similarity(0.99, 1)
        results, _ = await self.search(self.searcher(), "wheelbarrow", min_similarity=0.0)
        self.assertNotIn("ghost", [r.metadata["file_id"] for r in results])


class VectorStateTests(SearchTestCase):
    async def test_stale_vectors_do_not_count_toward_the_score(self):
        stale = self.library.add("S:/lib/a/Thunder_Stale.wav", audio=0.9, text=0.9)
        fresh = self.library.add("S:/lib/a/Thunder_Fresh.wav", audio=0.3, text=0.3)
        self.library.artifact_counts = {
            "audio_vector": {"ready": 61, "stale": 1},
            "text_vector": {"ready": 61, "stale": 1},
        }
        self.library.ready = set(self.library.rows) - {stale}
        results, _ = await self.search(self.searcher(), min_similarity=0.15)
        self.assertEqual(results[0].metadata["file_id"], fresh)
        stale_result = next(r for r in results if r.metadata["file_id"] == stale)
        self.assertEqual(stale_result.metadata["audio_score"], 0.0)
        self.assertEqual(stale_result.metadata["semantic_score"], 0.0)

    async def test_readiness_is_not_queried_when_every_vector_is_ready(self):
        self.library.add("S:/lib/a/Thunder.wav", audio=0.5, text=0.5)
        await self.search(self.searcher())
        self.manager_for_test().get_ready_artifact_ids.assert_not_called()

    async def test_a_file_without_vectors_can_still_match_by_name(self):
        self.library.add("S:/lib/a/Thunder_New.wav")
        results, _ = await self.search(self.searcher(), min_similarity=0.15)
        self.assertEqual(self.names(results), ["Thunder_New.wav"])
        self.assertAlmostEqual(results[0].similarity, 0.6, places=4)
        self.assertEqual(results[0].metadata["audio_score"], 0.0)

    async def test_without_any_vector_index_keywords_rank_alone(self):
        self.library.add("S:/lib/a/Thunder.wav")
        results, stats = await self.search(self.searcher(text=False), embedder=None)
        self.assertEqual(results[0].filename, "Thunder.wav")
        self.assertAlmostEqual(results[0].similarity, 1.0)
        self.assertFalse(stats["embedder_available"])
        self.assertFalse(stats["text_index_available"])
        self.assertEqual(stats["weights"]["keyword"], 1.0)

    async def test_a_failed_vector_fetch_falls_back_to_the_other_branch(self):
        self.library.add("S:/lib/a/Thunder.wav", audio=0.5, text=0.5)
        searcher = self.searcher(audio_collection=FakeCollection(self.library.audio, fail_get=True))
        results, stats = await self.search(searcher)
        self.assertEqual(results[0].filename, "Thunder.wav")
        self.assertEqual(results[0].metadata["audio_score"], 0.0)
        self.assertGreater(results[0].metadata["text_score"], 0.0)
        self.assertEqual(stats["weights"]["audio"], 0.0)
        self.assertAlmostEqual(stats["weights"]["text"], 0.4)

    async def test_a_failed_nearest_search_keeps_keyword_matches(self):
        self.library.add("S:/lib/a/Thunder.wav", audio=0.5, text=0.5)
        searcher = self.searcher(
            audio_collection=FakeCollection(self.library.audio, fail_query=True),
            text_collection=FakeCollection(self.library.text, fail_query=True),
        )
        results, _ = await self.search(searcher, min_similarity=0.15)
        self.assertEqual(self.names(results), ["Thunder.wav"])

    async def test_partly_indexed_library_still_gets_a_sample(self):
        self.library.add("S:/lib/a/Thunder.wav", audio=0.9, text=0.9)
        with mock.patch.object(search_engine_module, "LIBRARY_SAMPLE_SIZE", 1):
            results, _ = await self.search(self.searcher())
        self.assertEqual(results[0].filename, "Thunder.wav")


class QueryCacheBehaviourTests(SearchTestCase):
    async def test_repeating_a_search_is_served_from_the_cache(self):
        self.library.add("S:/lib/a/Thunder.wav", audio=0.5, text=0.5)
        searcher = self.searcher()
        first, first_stats = await self.search(searcher, use_cache=True)
        second, second_stats = await self.search(searcher, use_cache=True)
        self.assertFalse(first_stats["cache_hit"])
        self.assertTrue(second_stats["cache_hit"])
        self.assertEqual(self.names(first), self.names(second))

    async def test_searching_does_not_change_the_identity_the_searcher_is_kept_by(self):
        # The factories replace a searcher whose fingerprint differs from the
        # manifests', which threw the cache away after every search.
        searcher = self.searcher()
        searcher.model_fingerprint = "audio-manifest|text-manifest"
        await self.search(searcher)
        self.assertEqual(searcher.model_fingerprint, "audio-manifest|text-manifest")

    async def test_a_new_file_ends_cached_results(self):
        searcher = self.searcher()
        first, _ = await self.search(searcher, min_similarity=0.15, use_cache=True)
        self.assertEqual(self.names(first), [])
        self.library.add("S:/lib/a/Thunder.wav", audio=0.0, text=0.0)
        self.library.signature = (2, 2, 0)
        second, stats = await self.search(searcher, min_similarity=0.15, use_cache=True)
        self.assertFalse(stats["cache_hit"])
        self.assertEqual(self.names(second), ["Thunder.wav"])


class KeywordIndexCacheTests(SearchTestCase):
    async def test_search_stays_off_the_event_loop_and_never_loads_clap(self):
        main_thread = threading.get_ident()
        build_threads = []
        original = self.library.manager
        manager = original()
        rows = manager.get_keyword_search_rows.side_effect

        def recording(project):
            build_threads.append(threading.get_ident())
            return rows(project)

        manager.get_keyword_search_rows.side_effect = recording
        self._manager = manager
        self.library.add("S:/lib/a/Thunder.wav", audio=0.5, text=0.5)
        with mock.patch(
            "core.embedder.get_embedder",
            side_effect=AssertionError("search must not load CLAP"),
        ):
            await self.search(self.searcher())
        manager.get_keyword_search_rows.assert_called_once_with("project-one")
        self.assertEqual(len(build_threads), 1)
        self.assertNotEqual(build_threads[0], main_thread)
        self.assertNotIn(main_thread, self.embedder.threads)

    async def test_index_is_reused_until_the_file_list_changes(self):
        searcher = self.searcher()
        await self.search(searcher)
        await self.search(searcher)
        manager = self.manager_for_test()
        self.assertEqual(manager.get_keyword_search_rows.call_count, 1)

        self.library.add("S:/lib/a/Thunder_New.wav", audio=0.0, text=0.0)
        self.library.signature = (2, 2, 0)
        results, _ = await self.search(searcher, min_similarity=0.15)
        self.assertEqual(manager.get_keyword_search_rows.call_count, 2)
        self.assertEqual(self.names(results), ["Thunder_New.wav"])

    async def test_projects_do_not_share_an_index(self):
        searcher = self.searcher()
        await self.search(searcher)
        other = self.searcher()
        other.project_id = "project-two"
        await self.search(other)
        self.assertEqual(self.manager_for_test().get_keyword_search_rows.call_count, 2)

    async def test_resetting_a_project_forgets_its_index(self):
        searcher = self.searcher()
        await self.search(searcher)
        search_engine_module.reset_optimized_searcher("project-one")
        self.assertNotIn("project-one", search_engine_module._keyword_indexes)
        await self.search(searcher)
        self.assertEqual(self.manager_for_test().get_keyword_search_rows.call_count, 2)

    async def test_library_sample_is_read_once_per_searcher(self):
        audio = FakeCollection(self.library.audio)
        searcher = self.searcher(audio_collection=audio)
        with mock.patch.object(FakeCollection, "get", autospec=True, side_effect=FakeCollection.get) as get:
            await self.search(searcher)
            first = get.call_count
            await self.search(searcher)
            second = get.call_count - first
        self.assertGreater(first, second)


if __name__ == "__main__":
    unittest.main()

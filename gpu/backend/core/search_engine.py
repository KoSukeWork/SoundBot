# -*- coding: utf-8 -*-
# SoundBot - AI 音效管理器
# Copyright (C) 2026 Nagisa_Huckrick (胡杨)
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
优化后的语义搜索引擎

特性：
1. 关键词 + 音频 + 文本元数据混合排序（权重与含义见 core.ranking）
2. 查询缓存 - 缓存常用查询的结果
3. 异步搜索 - 支持 WebSocket 进度推送
4. 中文优化 - 支持中文分词和 UCS 关键词扩展
"""

import os
import time
import logging
import asyncio
import numpy as np
import json
from typing import List, Optional, Dict, Any, Tuple, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import threading
from pathlib import Path

import config
from core.embedder import (
    peek_embedder,
    get_embedder_fingerprint,
    get_text_embedding_config_fingerprint,
    normalize_embedding,
)
from core.indexer import get_collection_revision, safe_project_chroma_path
from core.ranking import (
    EXPANSION_WEIGHT,
    KeywordIndex,
    QueryVariant,
    combined_scores,
    effective_weights,
    has_content_words,
    keyword_candidates,
    semantic_scores,
    z_scores,
)
from core.searcher import (
    SearchResult,
    AudioSearcher,
    MetadataTextSearcher,
    build_chroma_where,
    cosine_similarity_from_distance,
)

logger = logging.getLogger(__name__)


# Files whose keyword match earns a semantic score. Vectors cost about 40 us per
# file and index to fetch, which bounds the slowest search near 5 seconds.
MAX_KEYWORD_CANDIDATES = 50_000
# Nearest neighbours requested for each query variant from each vector index.
MAX_NEAREST_CANDIDATES = 1000
# Enough to place a query's mean and spread within 0.08 z of the true values at
# 830k files; tested against the full library.
LIBRARY_SAMPLE_SIZE = 20_000
MIN_RANDOM_SAMPLE = 1000
MAX_QUERY_VARIANTS = 12
VECTOR_BATCH_SIZE = 5000

# Tokenizing every filename takes seconds, so it happens once per file-list change.
_keyword_indexes: Dict[str, Tuple[Tuple[int, ...], KeywordIndex]] = {}
_keyword_index_lock = threading.Lock()


def _unit_vectors(embeddings: Any) -> np.ndarray:
    vectors = np.asarray(embeddings, dtype=np.float32)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)


@dataclass
class _VectorBranch:
    """One vector index's view of the candidates: a row per candidate file."""

    vectors: Optional[np.ndarray]
    present: np.ndarray
    sample: np.ndarray
    queries: Sequence[np.ndarray]

    def z_scores(self, variant: int) -> np.ndarray:
        """How far each file stands out; a file without a vector counts as typical."""
        if self.vectors is None or not len(self.sample):
            return np.zeros(len(self.present), dtype=np.float32)
        query = self.queries[variant]
        scores = z_scores(self.vectors @ query, self.sample @ query)
        scores[~self.present] = 0.0
        return scores

    def similarity(self, variant: int, row: int) -> float:
        if self.vectors is None or not self.present[row]:
            return 0.0
        return float(self.vectors[row] @ self.queries[variant])



@dataclass
class SearchCacheEntry:
    """搜索结果缓存条目"""
    query_hash: str
    results: List[SearchResult]
    timestamp: float
    total_count: int


class QueryCache:
    """查询缓存管理器"""

    def __init__(self, max_size: int = 100, ttl: float = 3600):
        """
        初始化缓存

        Args:
            max_size: 最大缓存条目数
            ttl: 缓存过期时间（秒）
        """
        self._cache: Dict[str, SearchCacheEntry] = {}
        self._max_size = max_size
        self._ttl = ttl
        self._lock = asyncio.Lock()

    def _hash_query(self, query: str, **kwargs) -> str:
        """生成查询的哈希值"""
        # JSON canonicalisation keeps nested filters stable regardless of dict
        # insertion order.  Project/revision/model context is supplied by the
        # caller and therefore participates in every key.
        payload = {"query": query, **kwargs}
        key = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    async def get(self, query: str, **kwargs) -> Optional[SearchCacheEntry]:
        """获取缓存结果"""
        async with self._lock:
            query_hash = self._hash_query(query, **kwargs)
            entry = self._cache.get(query_hash)

            if entry is None:
                return None

            # 检查是否过期
            if time.time() - entry.timestamp > self._ttl:
                del self._cache[query_hash]
                return None

            return entry

    async def set(self, query: str, results: List[SearchResult], total_count: int, **kwargs):
        """设置缓存结果"""
        async with self._lock:
            query_hash = self._hash_query(query, **kwargs)

            # 清理过期条目
            current_time = time.time()
            expired_keys = [
                k for k, v in self._cache.items()
                if current_time - v.timestamp > self._ttl
            ]
            for k in expired_keys:
                del self._cache[k]

            # 如果缓存满了，删除最旧的条目
            if len(self._cache) >= self._max_size:
                oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k].timestamp)
                del self._cache[oldest_key]

            self._cache[query_hash] = SearchCacheEntry(
                query_hash=query_hash,
                results=results,
                timestamp=current_time,
                total_count=total_count
            )

    async def clear(self):
        """清空缓存"""
        async with self._lock:
            self._cache.clear()

    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        return {
            "size": len(self._cache),
            "max_size": self._max_size,
            "ttl": self._ttl
        }


class ChineseTextProcessor:
    """中文文本处理器 - 使用 UCS 关键词库 + jieba 分词"""

    def __init__(self):
        # 惰性加载 UCS 关键词
        from core.ucs_keywords import UCSKeywordProcessor
        self._ucs_processor = UCSKeywordProcessor()

    def extract_keywords(self, text: str) -> List[str]:
        """提取关键词（使用 UCS 库）"""
        return self._ucs_processor.extract_keywords(text)

    def expand_query(self, query: str) -> List[str]:
        """扩展查询（使用 UCS 库 + 中文分词）"""
        return self._ucs_processor.expand_query_with_tokenization(query)

    def tokenize(self, text: str) -> List[str]:
        """中文分词"""
        return self._ucs_processor.tokenize(text)


class OptimizedAudioSearcher(AudioSearcher):
    """
    优化的音频搜索器 - 混合排序

    候选文件来自关键词匹配和两个向量索引的近邻，再统一按 core.ranking 的公式打分。
    中文分词和 UCS 关键词只作为较低权重的扩展查询。
    """

    def __init__(self, *args, **kwargs):
        self.project_id = str(kwargs.pop("project_id", None) or config.CURRENT_PROJECT_ID)
        self.index_revision = int(kwargs.pop("index_revision", 0))
        self.model_fingerprint = kwargs.pop("model_fingerprint", None)
        self.text_collection_name = kwargs.pop(
            "text_collection_name", "text_metadata_embeddings"
        )
        # 使用工程目录而非 db 目录
        persist_directory = kwargs.get('persist_directory')
        if persist_directory is None:
            persist_directory = str(safe_project_chroma_path(self.project_id))
        kwargs['persist_directory'] = persist_directory
        kwargs['project_id'] = self.project_id
        kwargs['index_revision'] = self.index_revision
        kwargs['model_fingerprint'] = self.model_fingerprint

        super().__init__(*args, **kwargs)
        self._text_searcher = MetadataTextSearcher(
            persist_directory=persist_directory,
            collection_name=self.text_collection_name,
            project_id=self.project_id,
        )
        self._query_cache = QueryCache(max_size=100, ttl=3600)
        self._text_processor = ChineseTextProcessor()
        # 加载配置
        self._keyword_boost = getattr(config, 'KEYWORD_BOOST_FACTOR', 1.2)
        self._semantic_decay = getattr(config, 'SEMANTIC_DECAY_FACTOR', 1.0)
        self._library_samples: Dict[str, np.ndarray] = {}

    def _single_query_semantic_search(
        self,
        query: str,
        query_embedding: np.ndarray,
        top_k: int,
        min_similarity: float,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """
        单查询语义搜索（用于查询扩展的多路召回）

        与 _semantic_search 不同，这里不应用自适应评分，
        直接使用原始语义相似度
        """
        where_clause = build_chroma_where(filters)

        collection_count = int(self.collection.count())
        if collection_count <= 0 or self.needs_rebuild:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, collection_count),
            where=where_clause
        )

        search_results = []
        if results and results.get("ids") and len(results["ids"]) > 0:
            ids = results["ids"][0]
            distances = results["distances"][0]
            metadatas = results["metadatas"][0]

            for i, file_id in enumerate(ids):
                distance = distances[i]
                semantic_sim = cosine_similarity_from_distance(distance)

                if semantic_sim < min_similarity:
                    continue

                metadata = dict(metadatas[i] or {})
                metadata["file_id"] = str(file_id)

                search_results.append(SearchResult(
                    file_path=metadata.get("file_path", ""),
                    filename=metadata.get("filename", ""),
                    similarity=semantic_sim,
                    duration=metadata.get("duration", 0.0),
                    format=metadata.get("format", "") or "",
                    metadata={
                        **metadata,
                        "semantic_score": semantic_sim,
                        "keyword_score": 0.0,
                        "matched_query": query
                    }
                ))

        return search_results

    @staticmethod
    def _configured_text_fingerprint() -> str:
        """Fingerprint provider/model configuration without hashing secrets."""
        try:
            return get_text_embedding_config_fingerprint()
        except Exception:
            return "text-config:unknown"

    def _keyword_index(self, signature: Tuple[int, ...]) -> KeywordIndex:
        """This project's word index, rebuilt only when its file list changed."""
        from core.database import get_db_manager

        manager = get_db_manager()
        with _keyword_index_lock:
            cached = _keyword_indexes.get(self.project_id)
            if cached is not None and cached[0] == signature:
                return cached[1]
            started = time.time()
            index = KeywordIndex(manager.get_keyword_search_rows(self.project_id))
            _keyword_indexes[self.project_id] = (signature, index)
            logger.info(
                "关键词索引已建立: %s 个文件, 耗时 %.1fs", index.size, time.time() - started
            )
            return index

    def _query_variants(
        self, query: str, alternatives: Optional[Sequence[str]] = None
    ) -> List[QueryVariant]:
        """The texts to search: what was asked, then dictionary expansions of it."""
        asked = [
            text
            for text in dict.fromkeys(
                str(item or "").strip() for item in (query, *(alternatives or ()))
            )
            if text
        ]
        weights = {text: 1.0 for text in asked}
        for text in asked:
            for expansion in self._text_processor.expand_query(text):
                if has_content_words(expansion):
                    weights.setdefault(expansion, EXPANSION_WEIGHT)
        return [
            QueryVariant(text, weight)
            for text, weight in list(weights.items())[:MAX_QUERY_VARIANTS]
        ]

    @staticmethod
    def _nearest_file_ids(
        collection: Any,
        queries: Sequence[np.ndarray],
        limit: int,
        filters: Optional[Dict[str, Any]],
        scope_ids: Optional[Sequence[str]] = None,
    ) -> List[str]:
        count = int(collection.count())
        if count <= 0:
            return []
        where = build_chroma_where(filters)
        embeddings = [vector.tolist() for vector in queries]
        if scope_ids is not None:
            best = [[] for _ in queries]
            for start in range(0, len(scope_ids), 4096):
                ids = list(scope_ids[start:start + 4096])
                result = collection.query(
                    query_embeddings=embeddings, ids=ids, n_results=min(limit, len(ids), count),
                    where=where, include=["distances"],
                )
                for i, (matches, distances) in enumerate(zip(result["ids"], result["distances"])):
                    best[i] = sorted([*best[i], *zip(distances, matches)])[:limit]
            return list(dict.fromkeys(file_id for matches in best for _, file_id in matches))
        raw = collection.query(
            query_embeddings=embeddings,
            n_results=min(limit, count),
            where=where,
            include=[],
        )
        return list(
            dict.fromkeys(file_id for ids in raw.get("ids") or [] for file_id in ids)
        )

    @staticmethod
    def _vectors_of(
        collection: Any, file_ids: Sequence[str]
    ) -> Tuple[Optional[np.ndarray], np.ndarray]:
        """Unit vectors for file_ids in order, and which files have one."""
        rows = {file_id: row for row, file_id in enumerate(file_ids)}
        present = np.zeros(len(file_ids), dtype=bool)
        matrix: Optional[np.ndarray] = None
        for start in range(0, len(file_ids), VECTOR_BATCH_SIZE):
            found = collection.get(
                ids=list(file_ids[start : start + VECTOR_BATCH_SIZE]),
                include=["embeddings"],
            )
            if not len(found["ids"]):
                continue
            vectors = _unit_vectors(found["embeddings"])
            if matrix is None:
                matrix = np.zeros((len(file_ids), vectors.shape[1]), dtype=np.float32)
            where = [rows[file_id] for file_id in found["ids"]]
            matrix[where] = vectors
            present[where] = True
        return matrix, present

    def _library_sample(
        self, kind: str, collection: Any, index: KeywordIndex
    ) -> np.ndarray:
        """Vectors from across the library, to judge what is typical for a query."""
        cached = self._library_samples.get(kind)
        if cached is not None:
            return cached
        picks = np.random.default_rng(0).choice(
            index.size, min(LIBRARY_SAMPLE_SIZE, index.size), replace=False
        )
        matrix, present = self._vectors_of(
            collection, [index.file_ids[position] for position in picks]
        )
        sample = matrix[present] if matrix is not None else np.zeros((0, 0), np.float32)
        if len(sample) < MIN_RANDOM_SAMPLE and int(collection.count()) > len(sample):
            # Mostly unindexed so far: random files rarely have vectors yet.
            found = collection.get(limit=LIBRARY_SAMPLE_SIZE, include=["embeddings"])
            if len(found["ids"]):
                sample = _unit_vectors(found["embeddings"])
        if len(sample):
            self._library_samples[kind] = sample
        return sample

    def _vector_branch(
        self,
        kind: str,
        collection: Any,
        queries: Sequence[np.ndarray],
        file_ids: Sequence[str],
        index: KeywordIndex,
        states: Mapping[str, int],
    ) -> "_VectorBranch":
        vectors, present = self._vectors_of(collection, file_ids)
        if int(states.get("ready", 0)) != sum(states.values()):
            # SQLite decides which Chroma rows are current: pending, failed and
            # stale rows may hold a vector of an older version of the file.
            from core.database import get_db_manager

            ready = get_db_manager().get_ready_artifact_ids(
                self.project_id,
                f"{kind}_vector",
                (file_id for file_id, has in zip(file_ids, present) if has),
            )
            present &= np.fromiter(
                (file_id in ready for file_id in file_ids), bool, len(file_ids)
            )
        return _VectorBranch(
            vectors, present, self._library_sample(kind, collection, index), queries
        )

    def _rank(
        self,
        index: KeywordIndex,
        variants: Sequence[QueryVariant],
        audio_queries: Optional[Sequence[np.ndarray]],
        text_queries: Optional[Sequence[np.ndarray]],
        artifact_counts: Mapping[str, Mapping[str, int]],
        *,
        top_k: int,
        offset: int,
        min_similarity: float,
        filters: Optional[Dict[str, Any]],
        scope_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[SearchResult], int, Dict[str, float]]:
        """Score keyword matches and nearest neighbours; return the requested page."""
        keyword_by_variant = [index.score(variant.text) for variant in variants]
        allowed = index.allowed(filters)
        if scope_ids is not None:
            scoped = np.zeros(index.size, dtype=bool)
            scoped[[index.positions[file_id] for file_id in scope_ids if file_id in index.positions]] = True
            allowed = scoped if allowed is None else allowed & scoped
        best_keyword = np.max(
            [v.weight * s for v, s in zip(variants, keyword_by_variant)], axis=0
        )
        if allowed is not None:
            best_keyword = best_keyword * allowed
        pools = [keyword_candidates(best_keyword, MAX_KEYWORD_CANDIDATES)]
        nearest = min(max((offset + top_k) * 3, 100), MAX_NEAREST_CANDIDATES)
        branches = (
            ("audio", self.collection, audio_queries),
            ("text", self._text_searcher.collection, text_queries),
        )
        for kind, collection, queries in branches:
            if queries is None:
                continue
            try:
                found = self._nearest_file_ids(collection, queries, nearest, filters, scope_ids)
            except Exception as exc:
                logger.warning("%s 向量检索失败，只用其余结果: %s", kind, exc)
                continue
            pools.append(
                np.array(
                    [index.positions[f] for f in found if f in index.positions],
                    dtype=np.int64,
                )
            )
        candidates = np.unique(np.concatenate(pools).astype(np.int64))
        if allowed is not None:
            candidates = candidates[allowed[candidates]]
        file_ids = [index.file_ids[position] for position in candidates]

        loaded: Dict[str, Optional[_VectorBranch]] = {"audio": None, "text": None}
        for kind, collection, queries in branches:
            if queries is None or not file_ids:
                continue
            try:
                loaded[kind] = self._vector_branch(
                    kind,
                    collection,
                    queries,
                    file_ids,
                    index,
                    artifact_counts.get(f"{kind}_vector", {}),
                )
            except Exception as exc:
                logger.warning("读取 %s 向量失败，按可用分支排序: %s", kind, exc)
        audio, text = loaded["audio"], loaded["text"]

        size = len(candidates)
        best = np.full(size, -1.0, dtype=np.float32)
        keyword_best = np.zeros(size, dtype=np.float32)
        semantic_best = np.zeros(size, dtype=np.float32)
        chosen = np.zeros(size, dtype=np.int32)
        for number, variant in enumerate(variants):
            keyword = keyword_by_variant[number][candidates]
            semantic = semantic_scores(
                audio.z_scores(number) if audio else None,
                text.z_scores(number) if text else None,
            )
            score = variant.weight * combined_scores(keyword, semantic)
            better = score > best
            best[better] = score[better]
            keyword_best[better] = keyword[better]
            if semantic is not None:
                semantic_best[better] = semantic[better]
            chosen[better] = number

        order = np.argsort(-best, kind="stable")
        order = order[best[order] >= min_similarity]
        page = order[offset : offset + top_k]
        weights = effective_weights(audio is not None, text is not None)

        from core.database import get_db_manager

        rows = {
            row["file_uuid"]: row
            for row in get_db_manager().get_search_result_rows(
                self.project_id, [file_ids[row] for row in page]
            )
        }
        results: List[SearchResult] = []
        for row in page:
            record = rows.get(file_ids[row])
            if record is None:
                continue  # Removed from the library after the index was built.
            filename = record["filename"]
            file_format = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
            results.append(
                SearchResult(
                    file_path=record["path"],
                    filename=filename,
                    similarity=float(np.clip(best[row], 0.0, 1.0)),
                    duration=record["duration"] or 0.0,
                    format=file_format,
                    metadata={
                        "file_id": file_ids[row],
                        "file_path": record["path"],
                        "filename": filename,
                        "duration": record["duration"],
                        "format": file_format,
                        "size": record["file_size"],
                        "sample_rate": record["sample_rate"],
                        "channels": record["channels"],
                        "keyword_score": float(keyword_best[row]),
                        "semantic_score": float(semantic_best[row]),
                        "audio_score": audio.similarity(chosen[row], row) if audio else 0.0,
                        "text_score": text.similarity(chosen[row], row) if text else 0.0,
                        "score_weights": weights,
                        "matched_query": variants[chosen[row]].text,
                    },
                )
            )
        return results, len(order), weights

    async def search_async(
        self,
        query: str,
        top_k: Optional[int] = None,
        min_similarity: Optional[float] = None,
        filters: Optional[Dict[str, Any]] = None,
        use_cache: bool = True,
        progress_callback: Optional[Callable[[str, float], None]] = None,
        offset: int = 0,
        alternatives: Optional[Sequence[str]] = None,
        scope_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[SearchResult], Dict[str, Any]]:
        """Rank files for a query. See core.ranking for what the score means.

        alternatives are other wordings of the same request; a file only has to
        match one of them.
        """
        if top_k is None:
            top_k = config.TOP_K_RESULTS
        if min_similarity is None:
            min_similarity = config.SIMILARITY_THRESHOLD
        offset = max(0, int(offset))
        query = str(query or "").strip()
        if not query:
            return [], {"cache_hit": False, "total_found": 0, "returned": 0}

        start_time = time.time()
        stats = {"cache_hit": False, "query_expansion": False}

        async def report(stage: str, progress: float) -> None:
            if progress_callback:
                returned = progress_callback(stage, progress)
                if hasattr(returned, "__await__"):
                    await returned

        # Request paths may use only a model that background preload/indexing
        # has already made ready.  Never synchronously initialize CLAP here.
        embedder = peek_embedder()
        audio_fingerprint = (
            getattr(embedder, "fingerprint", None)
            or get_embedder_fingerprint(load=False)
            or self.model_fingerprint
        )

        from core.database import get_db_manager

        file_list = await asyncio.to_thread(
            get_db_manager().get_file_list_signature, self.project_id
        )
        cache_context = {
            "file_list": file_list,
            "top_k": int(top_k),
            "offset": offset,
            "alternatives": list(alternatives or ()),
            "min_similarity": float(min_similarity),
            "filters": filters or {},
            "project_id": self.project_id,
            "index_revision": self.index_revision,
            "audio_collection_revision": get_collection_revision(
                self.persist_directory, self.collection_name
            ),
            "text_collection_revision": get_collection_revision(
                self.persist_directory, self._text_searcher.collection_name
            ),
            "model_fingerprint": audio_fingerprint,
            "text_fingerprint": self._configured_text_fingerprint(),
        }
        if scope_ids is not None:
            cache_context["scope"] = hashlib.sha256("\0".join(scope_ids).encode()).hexdigest()

        await report("checking_cache", 0.1)

        if use_cache:
            cached = await self._query_cache.get(query, **cache_context)
            if cached:
                stats["cache_hit"] = True
                stats["duration"] = time.time() - start_time
                stats["total_found"] = cached.total_count
                stats["returned"] = len(cached.results)
                return cached.results, stats

        await report("preparing_query", 0.2)
        variants = self._query_variants(query, alternatives)
        if len(variants) > 1:
            stats["query_expansion"] = True
            stats["expanded_queries"] = [variant.text for variant in variants]

        await report("keyword_searching", 0.3)
        index = await asyncio.to_thread(self._keyword_index, file_list)
        artifact_counts = await asyncio.to_thread(
            get_db_manager().get_artifact_counts, self.project_id
        )

        audio_queries: Optional[List[np.ndarray]] = None
        audio_available = bool(
            embedder is not None
            and not self.needs_rebuild
            and int(self.collection.count()) > 0
            and artifact_counts["audio_vector"]["ready"] > 0
            and self.is_compatible_with(audio_fingerprint)
        )
        if audio_available:
            await report("generating_embedding", 0.5)
            try:
                audio_queries = await asyncio.to_thread(
                    lambda: [
                        normalize_embedding(embedder.text_to_embedding(variant.text))
                        for variant in variants
                    ]
                )
            except Exception as exc:
                audio_available = False
                logger.warning("音频语义查询失败，按可用分支降级: %s", exc)

        await report("text_metadata_searching", 0.75)
        text_queries: Optional[List[np.ndarray]] = None
        text_available = bool(
            not self._text_searcher.needs_rebuild
            and int(self._text_searcher.collection.count()) > 0
            and artifact_counts["text_vector"]["ready"] > 0
        )
        if text_available:
            try:
                text_queries = await self._text_searcher.embed_queries(
                    [variant.text for variant in variants]
                )
            except Exception as exc:
                logger.warning("文本元数据索引查询失败，按可用分支降级: %s", exc)
            text_available = text_queries is not None

        await report("ranking_results", 0.85)
        final_results, total_found, weights = await asyncio.to_thread(
            self._rank,
            index,
            variants,
            audio_queries,
            text_queries,
            artifact_counts,
            top_k=int(top_k),
            offset=offset,
            min_similarity=float(min_similarity),
            filters=filters,
            scope_ids=scope_ids,
        )

        await report("caching", 0.95)
        if use_cache:
            await self._query_cache.set(
                query,
                final_results,
                total_found,
                **cache_context,
            )

        await report("complete", 1.0)

        stats["duration"] = time.time() - start_time
        stats["total_found"] = total_found
        stats["returned"] = len(final_results)
        stats["embedder_available"] = audio_available
        stats["text_index_available"] = text_available
        stats["weights"] = weights

        return final_results, stats

    def _vector_search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        min_similarity: float,
        filters: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """执行向量搜索"""
        where_clause = build_chroma_where(filters)

        collection_count = int(self.collection.count())
        if collection_count <= 0 or self.needs_rebuild:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, collection_count),
            where=where_clause
        )

        search_results = []
        if results and results.get("ids") and len(results["ids"]) > 0:
            ids = results["ids"][0]
            distances = results["distances"][0]
            metadatas = results["metadatas"][0]

            for i, file_id in enumerate(ids):
                distance = distances[i]
                similarity = cosine_similarity_from_distance(distance)

                if similarity < min_similarity:
                    continue

                metadata = dict(metadatas[i] or {})
                metadata["file_id"] = str(file_id)

                search_results.append(SearchResult(
                    file_path=metadata.get("file_path", ""),
                    filename=metadata.get("filename", ""),
                    similarity=similarity,
                    duration=metadata.get("duration", 0.0),
                    format=metadata.get("format", "") or "",
                    metadata=metadata
                ))

        return search_results

    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        return self._query_cache.get_stats()

    async def clear_cache(self):
        """清空缓存"""
        await self._query_cache.clear()

    def get_collection_stats(self) -> Dict[str, Any]:
        """获取 Collection 统计信息"""
        try:
            count = self.collection.count()
            return {
                "total_count": count,
                "collection_name": self.collection_name,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            logger.error(f"获取统计信息失败: {e}")
            return {"total_count": 0}

    def get_all_indexed_files(self) -> List[Dict[str, Any]]:
        """获取所有已索引的文件"""
        try:
            results = self.collection.get()
            files = []
            if results and results.get("metadatas"):
                for metadata in results["metadatas"]:
                    files.append(metadata)
            return files
        except Exception as e:
            logger.error(f"获取索引文件列表失败: {e}")
            return []


# 全局优化的搜索器实例（按工程/collection 隔离）
_optimized_searchers: Dict[str, OptimizedAudioSearcher] = {}
_searcher_locks: Dict[str, asyncio.Lock] = {}
_optimized_sync_lock = threading.RLock()


def _optimized_key(
    persist_directory: Optional[str],
    collection_name: str,
    text_collection_name: str,
    project_id: Optional[str],
) -> str:
    resolved_project = str(project_id or config.CURRENT_PROJECT_ID)
    resolved_path = persist_directory or str(safe_project_chroma_path(resolved_project))
    return json.dumps(
        {
            "project": resolved_project,
            "path": os.path.normcase(str(Path(resolved_path).resolve(strict=False))),
            "collection": collection_name,
            "text_collection": text_collection_name,
        },
        sort_keys=True,
    )


async def get_optimized_searcher(
    persist_directory: Optional[str] = None,
    collection_name: str = "audio_embeddings",
    project_id: Optional[str] = None,
    index_revision: int = 0,
    model_fingerprint: Optional[str] = None,
    text_collection_name: str = "text_metadata_embeddings",
) -> OptimizedAudioSearcher:
    """获取优化的搜索器单例（线程安全）"""
    key = _optimized_key(
        persist_directory, collection_name, text_collection_name, project_id
    )
    lock = _searcher_locks.setdefault(key, asyncio.Lock())
    async with lock:
        searcher = _optimized_searchers.get(key)
        if (
            searcher is None
            or searcher.index_revision != int(index_revision)
            or (
                model_fingerprint is not None
                and searcher.model_fingerprint != model_fingerprint
            )
        ):
            searcher = OptimizedAudioSearcher(
                persist_directory=persist_directory,
                collection_name=collection_name,
                text_collection_name=text_collection_name,
                project_id=project_id,
                index_revision=index_revision,
                model_fingerprint=model_fingerprint,
            )
            with _optimized_sync_lock:
                _optimized_searchers[key] = searcher
        return searcher


def get_optimized_searcher_sync(
    persist_directory: Optional[str] = None,
    collection_name: str = "audio_embeddings",
    project_id: Optional[str] = None,
    index_revision: int = 0,
    model_fingerprint: Optional[str] = None,
    text_collection_name: str = "text_metadata_embeddings",
) -> OptimizedAudioSearcher:
    """获取优化的搜索器单例（同步版本，用于非异步上下文）"""
    key = _optimized_key(
        persist_directory, collection_name, text_collection_name, project_id
    )
    with _optimized_sync_lock:
        searcher = _optimized_searchers.get(key)
        if (
            searcher is None
            or searcher.index_revision != int(index_revision)
            or (
                model_fingerprint is not None
                and searcher.model_fingerprint != model_fingerprint
            )
        ):
            searcher = OptimizedAudioSearcher(
                persist_directory=persist_directory,
                collection_name=collection_name,
                text_collection_name=text_collection_name,
                project_id=project_id,
                index_revision=index_revision,
                model_fingerprint=model_fingerprint,
            )
            _optimized_searchers[key] = searcher
        return searcher


def reset_optimized_searcher(project_id: Optional[str] = None) -> None:
    """重置优化的搜索器单例"""
    with _keyword_index_lock:
        if project_id is None:
            _keyword_indexes.clear()
        else:
            _keyword_indexes.pop(project_id, None)
    with _optimized_sync_lock:
        if project_id is None:
            _optimized_searchers.clear()
            _searcher_locks.clear()
            return
        for key, searcher in list(_optimized_searchers.items()):
            if searcher.project_id == project_id:
                del _optimized_searchers[key]
                _searcher_locks.pop(key, None)

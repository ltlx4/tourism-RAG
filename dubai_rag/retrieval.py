from __future__ import annotations

import json
import re
from typing import ClassVar

from .models import SearchResult
from .providers import EmbeddingProvider, LLMProvider, ProviderError
from .store import ChunkStore

RETRIEVAL_MODES = ("hybrid", "lexical", "semantic", "rrf")


class HybridRetriever:
    """Retrieves chunks with FTS5, vectors, or source-aware fusion of both.

    ``mode`` selects the candidate generator: ``semantic`` ranks by embedding similarity;
    ``hybrid`` fuses lexical and semantic rankings with source-aware score bonuses; ``rrf``
    is the same fusion without those bonuses (plain reciprocal rank fusion); ``lexical``
    uses FTS5 alone. The application default is ``semantic`` (``RAG_RETRIEVAL_MODE``),
    chosen from the v2 benchmark in the README. The constructor keeps ``hybrid`` as its
    own default so earlier code and recorded benchmarks reproduce unchanged. Reranking
    and source diversification apply to every mode.
    """

    _TITLE_STOPWORDS: ClassVar[set[str]] = {
        "and",
        "the",
        "in",
        "of",
        "with",
        "dubai",
        "travel",
        "guide",
    }

    def __init__(
        self,
        store: ChunkStore,
        embeddings: EmbeddingProvider,
        llm: LLMProvider | None = None,
        candidate_k: int = 18,
        top_k: int = 6,
        enable_rerank: bool = True,
        mode: str = "hybrid",
    ):
        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"Unknown retrieval mode {mode!r}; expected one of {RETRIEVAL_MODES}")
        self.store = store
        self.embeddings = embeddings
        self.llm = llm
        self.candidate_k = candidate_k
        self.top_k = top_k
        self.enable_rerank = enable_rerank
        self.mode = mode

    def search(self, query: str) -> list[SearchResult]:
        if self.mode == "lexical":
            candidates = self._single(self.store.lexical_search(query, self.candidate_k), "lexical")
        elif self.mode == "semantic":
            vector = self.embeddings.embed([query])[0]
            candidates = self._single(
                self.store.semantic_search(vector, self.candidate_k), "semantic"
            )
        else:
            candidates = self._fuse(query)
        if self.enable_rerank and self.llm and candidates:
            candidates = self._rerank(query, candidates)
        return self._diversify(candidates)[: self.top_k]

    @staticmethod
    def _single(results: list[SearchResult], kind: str) -> list[SearchResult]:
        for rank, result in enumerate(results, 1):
            setattr(result, f"{kind}_rank", rank)
            setattr(result, f"{kind}_score", result.score)
        return results

    def _fuse(self, query: str) -> list[SearchResult]:
        lexical = self.store.lexical_search(query, self.candidate_k)
        vector = self.embeddings.embed([query])[0]
        semantic = self.store.semantic_search(vector, self.candidate_k)
        query_terms = set(re.findall(r"[\w']+", query.lower()))

        fused: dict[str, SearchResult] = {}
        lexical_bonus: dict[str, float] = {}
        semantic_bonus: dict[str, float] = {}
        lexical_max = max((result.score for result in lexical), default=1.0)
        semantic_max = max((max(result.score, 0) for result in semantic), default=1.0)
        for rank, result in enumerate(lexical, 1):
            item = fused.setdefault(
                result.chunk.chunk_id, SearchResult(chunk=result.chunk, score=0.0)
            )
            item.score += 1 / (60 + rank)
            item.lexical_rank = rank
            item.lexical_score = result.score
            lexical_bonus[result.chunk.source_id] = max(
                lexical_bonus.get(result.chunk.source_id, 0),
                0.01 * result.score / lexical_max,
            )
        for rank, result in enumerate(semantic, 1):
            item = fused.setdefault(
                result.chunk.chunk_id, SearchResult(chunk=result.chunk, score=0.0)
            )
            item.score += 1 / (60 + rank)
            item.semantic_rank = rank
            item.semantic_score = result.score
            semantic_bonus[result.chunk.source_id] = max(
                semantic_bonus.get(result.chunk.source_id, 0),
                max(0, 0.005 * result.score / semantic_max),
            )

        if self.mode == "rrf":
            return sorted(fused.values(), key=lambda item: item.score, reverse=True)[
                : self.candidate_k
            ]
        for result in fused.values():
            result.score += lexical_bonus.get(result.chunk.source_id, 0) + semantic_bonus.get(
                result.chunk.source_id, 0
            )
            title_terms = {
                term
                for term in re.findall(r"[\w']+", result.chunk.title.lower())
                if term not in self._TITLE_STOPWORDS
            }
            if title_terms & query_terms:
                result.score += 0.006

        return sorted(fused.values(), key=lambda item: item.score, reverse=True)[: self.candidate_k]

    @staticmethod
    def _diversify(candidates: list[SearchResult]) -> list[SearchResult]:
        seen: set[str] = set()
        unique = []
        duplicates = []
        for candidate in candidates:
            if candidate.chunk.source_id in seen:
                duplicates.append(candidate)
            else:
                seen.add(candidate.chunk.source_id)
                unique.append(candidate)
        return unique + duplicates

    def _rerank(self, query: str, candidates: list[SearchResult]) -> list[SearchResult]:
        snippets = [
            {"id": result.chunk.chunk_id, "text": result.chunk.text[:500]}
            for result in candidates[:8]
        ]
        prompt = (
            "Score each passage's relevance to the travel question from 0 to 10. "
            "Return only a JSON object mapping passage id to numeric score.\n"
            f"Question: {query}\nPassages: {json.dumps(snippets, ensure_ascii=False)}"
        )
        try:
            response = self.llm.chat([{"role": "user", "content": prompt}], temperature=0)
            match = re.search(r"\{[^{}]*\}", response, re.DOTALL)
            scores = json.loads(match.group(0)) if match else {}
            for result in candidates:
                result.rerank_score = float(scores.get(result.chunk.chunk_id, 0))
            return sorted(
                candidates,
                key=lambda item: (item.rerank_score or 0, item.score),
                reverse=True,
            )
        except (ProviderError, ValueError, TypeError, json.JSONDecodeError):
            return candidates

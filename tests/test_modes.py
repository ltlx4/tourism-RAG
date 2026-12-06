from dataclasses import replace
from pathlib import Path

import pytest

from dubai_rag.config import Settings
from dubai_rag.ingest import ingest_directory
from dubai_rag.providers import HashEmbedding, LLMProvider
from dubai_rag.retrieval import RETRIEVAL_MODES, HybridRetriever
from dubai_rag.service import ABSTAIN_ANSWER, RAGService
from dubai_rag.store import ChunkStore

CORPUS = Path(__file__).parents[1] / "data" / "corpus"


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> ChunkStore:
    store = ChunkStore(tmp_path_factory.mktemp("modes") / "test.db")
    ingest_directory(CORPUS, store, HashEmbedding())
    return store


def _retriever(store: ChunkStore, mode: str = "hybrid", **kwargs) -> HybridRetriever:
    return HybridRetriever(
        store, HashEmbedding(), enable_rerank=False, top_k=5, mode=mode, **kwargs
    )


def test_default_mode_is_hybrid_and_matches_explicit_hybrid(store: ChunkStore):
    query = "How do I cross Dubai Creek by abra?"
    default = HybridRetriever(store, HashEmbedding(), enable_rerank=False, top_k=5)

    assert default.mode == "hybrid"
    assert [r.chunk.chunk_id for r in default.search(query)] == [
        r.chunk.chunk_id for r in _retriever(store, "hybrid").search(query)
    ]


def test_single_signal_modes_only_use_their_own_ranking(store: ChunkStore):
    lexical = _retriever(store, "lexical").search("spice and gold souks")
    semantic = _retriever(store, "semantic").search("spice and gold souks")

    assert lexical and semantic
    assert all(r.lexical_rank and r.semantic_rank is None for r in lexical)
    assert all(r.semantic_score is not None and r.lexical_rank is None for r in semantic)


@pytest.mark.parametrize("mode", RETRIEVAL_MODES)
def test_every_mode_returns_diversified_results(store: ChunkStore, mode: str):
    results = _retriever(store, mode).search("Where can I see yachts and walk around JBR?")
    sources = [r.chunk.source_id for r in results]

    assert len(results) == 5
    assert "marina" in sources
    # Distinct sources come before repeated ones.
    first_repeat = next((i for i, s in enumerate(sources) if s in sources[:i]), len(sources))
    assert len(set(sources[:first_repeat])) == first_repeat


def test_unknown_mode_is_rejected(store: ChunkStore):
    with pytest.raises(ValueError, match="Unknown retrieval mode"):
        _retriever(store, "bm25")


class RecordingLLM(LLMProvider):
    def __init__(self):
        self.calls = 0

    def chat(self, messages, temperature=0.2):
        self.calls += 1
        return "Use the Metro and an abra for Old Dubai [1]."


def _service(store: ChunkStore, threshold: float) -> tuple[RAGService, RecordingLLM]:
    llm = RecordingLLM()
    settings = replace(Settings.from_env(), abstain_threshold=threshold, top_k=4)
    retriever = HybridRetriever(store, HashEmbedding(), llm, enable_rerank=False, top_k=4)
    return RAGService(settings, retriever, llm), llm


def test_threshold_abstention_skips_the_llm(store: ChunkStore):
    service, llm = _service(store, threshold=0.99)
    response = service.answer("How do I reach Old Dubai by Metro?")

    assert response["abstained"] is True
    assert response["answer"] == ABSTAIN_ANSWER
    assert response["sources"] == []
    assert llm.calls == 0


def test_abstention_is_disabled_by_default(store: ChunkStore):
    service, llm = _service(store, threshold=0.0)
    response = service.answer("How do I reach Old Dubai by Metro?")

    assert response["abstained"] is False
    assert 0 < response["retrieval_confidence"] <= 1
    assert llm.calls == 1


def test_settings_defaults_keep_behaviour_unchanged(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("RAG_RETRIEVAL_MODE", raising=False)
    monkeypatch.delenv("RAG_ABSTAIN_THRESHOLD", raising=False)
    monkeypatch.setattr("dubai_rag.config._load_dotenv", lambda *args, **kwargs: None)
    settings = Settings.from_env()

    assert settings.retrieval_mode == "hybrid"
    assert settings.abstain_threshold == 0.0

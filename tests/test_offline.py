"""Offline tests: no Groq key, no model download, no docker.
Qdrant runs in memory with fake embeddings, the LLM is replaced by a stub.

Run:  python -m pytest tests -q      (or:  python tests/test_offline.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage
from langchain_qdrant import QdrantVectorStore, RetrievalMode

from src import graph as graph_module
from src import retrieval
from src.data import load_anime, normalize_values, vocabulary
from src.ingesting import build_chunks
from src.retrieval import build_filter


def make_store(n=600):
    df = load_anime().head(n)
    chunks, ids = build_chunks(df, "testhash")
    store = QdrantVectorStore.from_documents(
        chunks, embedding=DeterministicFakeEmbedding(size=64), ids=ids,
        retrieval_mode=RetrievalMode.DENSE, location=":memory:", collection_name="test")
    return df, chunks, store


def test_cleaning():
    df = load_anime()
    assert not df["genres_list"].apply(lambda g: "Hentai" in g or "Erotica" in g).any()
    assert not df["rating"].fillna("").str.startswith("Rx").any()
    assert not df["synopsis"].str.contains("No synopsis has been added").any()
    assert not df["synopsis"].str.contains(r"\(Source:|Written by MAL Rewrite").any()


def test_chunks_have_header_and_metadata():
    df, chunks, _ = make_store(50)
    assert len(chunks) >= len(df)
    c = chunks[0]
    assert c.page_content.startswith("Title:") and "Synopsis:" in c.page_content
    assert isinstance(c.metadata["genres"], list) and isinstance(c.metadata["score"], float)
    assert len({c.metadata["anime_id"] for c in chunks}) == len(df)


def test_normalize_values():
    v = vocabulary()
    assert normalize_values(["sci fi", "ROMANCE", "unknown"], v["genres"], {"sci fi": "Sci-Fi"}) == ["Sci-Fi", "Romance"]


def test_filter_and_dedupe(monkeypatch=None):
    df, _, store = make_store()
    retrieval.get_store = lambda mode="dense": store
    flt = build_filter(genres=["Comedy", "Romance"], min_score=7.0, anime_type="TV")
    docs = retrieval.retrieve("school love story", k=5, mode="dense", use_reranker=False, flt=flt)
    assert docs, "the filter should keep some anime"
    for d in docs:
        m = d.metadata
        assert {"Comedy", "Romance"} <= set(m["genres"]) and m["score"] >= 7.0 and m["type"] == "TV"
    assert len({d.metadata["anime_id"] for d in docs}) == len(docs)       # no duplicates
    assert build_filter() is None


class FakeLLM:
    """Plays the role of ChatGroq."""
    def __init__(self, intent):
        self.intent = intent

    def with_structured_output(self, schema):
        outer = self

        class Runner:
            def invoke(self, prompt):
                return schema(intent=outer.intent, standalone_question="romance anime",
                              search_query="romance school", genres=["romance", "Sci Fi"], min_score=7.0)
        return Runner()

    def invoke(self, prompt):
        return AIMessage("Here is a recommendation: Anime X [1]")


def test_graph_rag_path():
    df, _, store = make_store()
    retrieval.get_store = lambda mode="dense": store
    graph_module.get_llm = lambda: FakeLLM("recommend")
    out = graph_module.graph.invoke({
        "question": "Je veux un anime romance", "history": [], "ui_filters": {"anime_type": "TV"},
        "settings": {"mode": "dense", "rerank": False, "k": 3}, "messages": []})
    assert out["answer"].startswith("Here is")
    assert out["filters"]["genres"] == ["Romance", "Sci-Fi"] and out["filters"]["anime_type"] == "TV"
    assert len(out["sources"]) <= 3
    # impossible filters -> relaxed retry
    out = graph_module.graph.invoke({
        "question": "x", "history": [], "ui_filters": {"min_score": 9.9},
        "settings": {"mode": "dense", "rerank": False}, "messages": []})
    assert out["relaxed"] is True and out["sources"]


def test_graph_chitchat_path():
    graph_module.get_llm = lambda: FakeLLM("chitchat")
    out = graph_module.graph.invoke({"question": "hello", "history": [], "messages": []})
    assert out["answer"] and not out.get("sources")



class FakeToolLLM:
    """First answer = a tool call, second answer = the final text (what a real tool-calling model does)."""
    def __init__(self):
        self.calls = 0

    def with_structured_output(self, schema):
        return FakeLLM("stats").with_structured_output(schema)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage("", tool_calls=[{"name": "count_anime", "args": {"genre": "Romance", "min_score": 8}, "id": "1"}])
        tool_result = messages[-1].content
        return AIMessage(f"Result: {tool_result}")


def test_graph_agent_path():
    llm = FakeToolLLM()
    graph_module.get_llm = lambda: llm
    out = graph_module.graph.invoke({"question": "how many good romance anime?", "history": [], "messages": []})
    assert llm.calls == 2
    assert "anime match" in out["messages"][-1].content          # the tool really ran


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)

"""Backend entry point used by the Streamlit app (same role as src/chat.py in invoices_extractor)."""
from langchain_core.messages import AIMessage, HumanMessage

from src.graph import graph
from src.retrieval import format_doc


def ask_anime_question(question: str, history: list[dict] | None = None,
                       filters: dict | None = None, settings: dict | None = None) -> dict:
    """filters : {"genres": [...], "themes": [...], "anime_type": "TV", "min_score": 7.5, "year_from": 2000, "year_to": 2020}
    settings: {"mode": "hybrid" | "dense" | "sparse", "rerank": True, "k": 5}"""
    history = (history or [])[-6:]
    messages = [HumanMessage(m["content"]) if m["role"] == "user" else AIMessage(m["content"]) for m in history]
    messages.append(HumanMessage(question))

    result = graph.invoke(
        {"question": question, "history": history, "ui_filters": filters or {},
         "settings": settings or {}, "messages": messages},
        config={"recursion_limit": 12},
    )

    analysis = result.get("analysis", {})
    return {
        "answer": result.get("answer") or result["messages"][-1].content,
        "sources": result.get("sources", []),
        "contexts": [format_doc(d, i) for i, d in enumerate(result.get("documents", []), start=1)],   # for RAGAS
        "intent": analysis.get("intent"),
        "search_query": analysis.get("search_query"),
        "filters": {k: v for k, v in result.get("filters", {}).items() if v},
        "relaxed": result.get("relaxed", False),
    }

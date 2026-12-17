"""The assistant as a LangGraph graph (same building blocks as labs 15 and 16).

START -> analyze -> (route) -> retrieve -> generate -> END        recommendations / questions about one anime
                            -> agent <-> tools -> END              rankings and counts (tool calling)
                            -> chitchat -> END                     greetings, off-topic

analyze  : the LLM reads the question (+ chat history) and returns structured output:
           intent, English search query, genres / themes / type / min score ... (query rewriting, lab 13)
retrieve : Qdrant hybrid search WITH metadata filters, then cross-encoder reranking
generate : the LLM answers using only the retrieved anime and cites them with [1], [2]...
"""
from functools import lru_cache
from typing import Literal

from langchain_core.messages import SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field

from src import config
from src.data import GENRE_ALIASES, normalize_values, vocabulary
from src.retrieval import build_filter, docs_to_sources, format_context, retrieve
from src.tools import TOOLS


@lru_cache(maxsize=1)
def get_llm():
    from langchain_groq import ChatGroq        # needs GROQ_API_KEY in .env
    return ChatGroq(model=config.LLM_MODEL, temperature=0)


# ------------------------------------------------------------------ 1. state
class AnimeState(MessagesState):
    question: str
    history: list[dict]       # [{"role": "user" | "assistant", "content": "..."}]
    ui_filters: dict          # filters chosen in the Streamlit sidebar
    settings: dict            # retrieval mode / reranker / k (sidebar, benchmarks)
    analysis: dict
    filters: dict
    documents: list
    relaxed: bool
    answer: str
    sources: list[dict]


# ------------------------------------------------------------------ 2. analyze
class QueryAnalysis(BaseModel):
    intent: Literal["recommend", "lookup", "stats", "chitchat"] = Field(
        description="recommend: wants suggestions (by genre, mood, 'similar to X'...). "
                    "lookup: asks about one specific anime or describes a story to identify it. "
                    "stats: asks for a ranking, a top N or a count. "
                    "chitchat: greeting or unrelated to anime.")
    standalone_question: str = Field(description="The question rewritten so it can be understood without the chat history, same language as the user.")
    search_query: str = Field(description="Short ENGLISH search query describing the anime wanted (story, mood, keywords). No filters words like 'score'.")
    genres: list[str] = Field(default_factory=list, description="Genres the anime MUST have.")
    exclude_genres: list[str] = Field(default_factory=list, description="Genres the user does NOT want.")
    themes: list[str] = Field(default_factory=list, description="Themes the anime MUST have.")
    anime_type: Literal["TV", "Movie", "OVA", "ONA", "Special", "TV Special", "any"] = "any"
    min_score: float = Field(default=0, description="Minimum MyAnimeList score if the user asks for 'good' / 'best' anime (7.5 is good, 8.5 is excellent). 0 otherwise.")
    year_from: int = 0
    year_to: int = 0


def analyze_question(question: str, history: list[dict]) -> QueryAnalysis:
    v = vocabulary()
    chat = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-6:]) or "(empty)"
    prompt = f"""You prepare the search for an anime recommendation assistant.
Allowed genres: {', '.join(v['genres'])}
Allowed themes: {', '.join(v['themes'])}
Only use values of these lists. If the user asks for something that is not in the lists, put it in search_query instead.

Chat history:
{chat}

User question: {question}"""
    try:
        return get_llm().with_structured_output(QueryAnalysis).invoke(prompt)
    except Exception as e:                      # a bad LLM answer must not crash the app
        print("analyze failed, fallback to a plain search:", str(e)[:100])
        return QueryAnalysis(intent="recommend", standalone_question=question, search_query=question)


def analyze(state: AnimeState):
    analysis = analyze_question(state["question"], state.get("history", []))
    return {"analysis": analysis.model_dump()}


def route(state: AnimeState):
    intent = state["analysis"]["intent"]
    if intent == "chitchat":
        return "chitchat"
    if intent == "stats":
        return "agent"
    return "retrieve"


# ------------------------------------------------------------------ 3. retrieve
def merge_filters(analysis: dict, ui: dict) -> dict:
    """Filters found by the LLM + filters chosen in the sidebar (the sidebar adds constraints)."""
    v = vocabulary()
    genres = normalize_values(analysis.get("genres"), v["genres"], GENRE_ALIASES)
    themes = normalize_values(analysis.get("themes"), v["themes"])
    anime_type = analysis.get("anime_type")
    return {
        "genres": list(dict.fromkeys(genres + list(ui.get("genres") or []))),
        "exclude_genres": normalize_values(analysis.get("exclude_genres"), v["genres"], GENRE_ALIASES),
        "themes": list(dict.fromkeys(themes + list(ui.get("themes") or []))),
        "anime_type": ui.get("anime_type") or (anime_type if anime_type != "any" else None),
        "min_score": max(analysis.get("min_score") or 0, ui.get("min_score") or 0),
        "year_from": ui.get("year_from") or analysis.get("year_from") or None,
        "year_to": ui.get("year_to") or analysis.get("year_to") or None,
    }


def retrieve_node(state: AnimeState):
    settings = state.get("settings") or {}
    analysis = state["analysis"]
    filters = merge_filters(analysis, state.get("ui_filters") or {})
    query = analysis["search_query"] or state["question"]
    options = dict(k=settings.get("k", config.TOP_K), mode=settings.get("mode", "hybrid"),
                   use_reranker=settings.get("rerank", True))

    flt = build_filter(**filters)
    docs = retrieve(query, flt=flt, **options)

    relaxed = False
    if not docs and flt is not None:            # filters too strict: retry without them
        docs = retrieve(query, flt=None, **options)
        relaxed = True

    return {"filters": filters, "documents": docs, "relaxed": relaxed, "sources": docs_to_sources(docs)}


# ------------------------------------------------------------------ 4. generate
answer_prompt = ChatPromptTemplate.from_template('''
You are an anime recommendation assistant.
Answer the question using ONLY the anime listed in the context. Never invent an anime or a score.

Rules:
- Recommend at most 5 anime, the most relevant first.
- For each one: the title, one short sentence explaining why it fits, its genres and its score.
- After each anime, cite it with its number, like [1] or [2].
- If a question is about one specific anime, answer from its context.
- If no anime of the context fits, say "I don't know".
- Answer in the language of the question.
{note}
question:
{question}

context:
{context}
''')

RELAXED_NOTE = "- IMPORTANT: no anime matched all the requested filters, so say it and present the closest ones.\n"


def generate_answer(question: str, docs: list, relaxed: bool = False) -> str:
    """Also used by the benchmark notebook, so we evaluate exactly what the app does."""
    prompt = answer_prompt.invoke({
        "question": question,
        "context": format_context(docs),
        "note": RELAXED_NOTE if relaxed else "",
    })
    return get_llm().invoke(prompt).content


def generate(state: AnimeState):
    question = state["analysis"].get("standalone_question") or state["question"]
    answer = generate_answer(question, state["documents"], state.get("relaxed", False))
    return {"answer": answer}


# ------------------------------------------------------------------ 5. tool-calling agent (lab 16)
AGENT_SYSTEM = SystemMessage(
    "You are an anime assistant. Use the tools for every number, ranking or title: never guess. "
    "Give the MyAnimeList link of the anime you mention. Answer in the language of the user. "
    "If the tools return nothing, say you don't know."
)


def agent(state: AnimeState):
    llm = get_llm().bind_tools(TOOLS)
    return {"messages": [llm.invoke([AGENT_SYSTEM] + state["messages"])]}


# ------------------------------------------------------------------ 6. chit-chat
def chitchat(state: AnimeState):
    reply = get_llm().invoke([
        SystemMessage("You are a friendly anime assistant. Reply briefly. If the user is off topic, "
                      "say you can recommend anime by genre, theme or story, and answer questions about anime."),
        *state["messages"],
    ])
    return {"answer": reply.content}


# ------------------------------------------------------------------ 7. the graph
builder = StateGraph(AnimeState)
builder.add_node("analyze", analyze)
builder.add_node("retrieve", retrieve_node)
builder.add_node("generate", generate)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("chitchat", chitchat)

builder.add_edge(START, "analyze")
builder.add_conditional_edges("analyze", route, ["retrieve", "agent", "chitchat"])
builder.add_edge("retrieve", "generate")
builder.add_edge("generate", END)
builder.add_conditional_edges("agent", tools_condition)   # -> "tools" or END
builder.add_edge("tools", "agent")
builder.add_edge("chitchat", END)

graph = builder.compile()

if __name__ == "__main__":
    # Paste this output into https://mermaid.live to see the graph
    print(graph.get_graph().draw_mermaid())

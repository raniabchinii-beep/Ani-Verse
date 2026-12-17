import streamlit as st

from src import config
from src.chat import ask_anime_question
from src.data import vocabulary
from src.ingesting import create_or_update_qdrant_collection


# --------------------------------------------------
# Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Anime RAG",
    page_icon="🎌",
    layout="wide",
    initial_sidebar_state="expanded",
)

vocab = vocabulary()

EXAMPLES = [
    "Recommend me a romance comedy anime with a score above 7.5",
    "I'm looking for an anime about a mage who outlives her party",
    "What are the best sci-fi movies?",
    "How many isekai anime are there?",
]


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "chats" not in st.session_state:
    st.session_state.chats = {}

if "current_chat" not in st.session_state:
    st.session_state.current_chat = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def new_chat():
    chat_id = f"chat_{len(st.session_state.chats) + 1}"

    st.session_state.chats[chat_id] = {
        "title": "New chat",
        "messages": [],
    }

    st.session_state.current_chat = chat_id
    st.session_state.messages = st.session_state.chats[chat_id]["messages"]


def select_chat(chat_id):
    st.session_state.current_chat = chat_id
    st.session_state.messages = st.session_state.chats[chat_id]["messages"]


def run_ingestion():
    with st.spinner("Indexing the anime (embeddings + BM25 → Qdrant)... this takes a few minutes"):
        status = create_or_update_qdrant_collection()

    if status == "already_indexed":
        st.info("The dataset is already indexed.")
    else:
        st.success("Anime indexed successfully.")


@st.cache_data(ttl=20)
def qdrant_status():
    from qdrant_client import QdrantClient

    try:
        client = QdrantClient(url=config.QDRANT_URL, timeout=2)
        count = client.count(config.COLLECTION_NAME).count
        return f"🟢 Qdrant: {count:,} chunks indexed"
    except Exception:
        return "🔴 Qdrant not reachable or collection missing"


def render_sources(sources):
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})"):
        for s in sources:
            image_col, text_col = st.columns([1, 6])

            if s.get("image_url"):
                image_col.image(s["image_url"], width=70)

            year = s["year"] or "—"
            text_col.markdown(
                f"**[{s['number']}] [{s['title']}]({s['url']})**  \n"
                f"{s['type']} · {year} · ⭐ {s['score']}  \n"
                f"{', '.join(s['genres'])}"
            )


def render_details(message):
    """What the assistant understood: intent, search query, filters."""
    details = []
    if message.get("intent"):
        details.append(f"intent: {message['intent']}")
    if message.get("search_query"):
        details.append(f"search: “{message['search_query']}”")
    for key, value in (message.get("filters") or {}).items():
        details.append(f"{key}: {value}")
    if details:
        st.caption(" · ".join(details))
    if message.get("relaxed"):
        st.warning("No anime matched all the filters, so they were relaxed.")


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("🎌 Anime RAG")

    if st.button(
        "＋ New chat",
        use_container_width=True,
        type="primary",
    ):
        new_chat()
        st.rerun()

    st.divider()

    # --------------------------------------------------
    # Chats
    # --------------------------------------------------

    st.subheader("Chats")

    if not st.session_state.chats:
        st.caption("No conversations yet.")

    for chat_id, chat in st.session_state.chats.items():

        if st.button(
            chat["title"],
            key=f"chat_{chat_id}",
            use_container_width=True,
        ):
            select_chat(chat_id)
            st.rerun()

    st.divider()

    # --------------------------------------------------
    # Filters (added to what the assistant understands from the question)
    # --------------------------------------------------

    st.subheader("Anime filters")

    genres = st.multiselect("Genres (all of them)", vocab["genres"])
    themes = st.multiselect("Themes (all of them)", vocab["themes"])
    anime_type = st.selectbox("Type", ["Any"] + vocab["types"])
    min_score = st.slider("Minimum score", 0.0, 9.5, 0.0, step=0.1)

    use_years = st.checkbox("Filter by premiere year (TV only)")
    year_from, year_to = st.slider(
        "Years", 1960, 2025, (2000, 2025), disabled=not use_years
    )

    filters = {
        "genres": genres,
        "themes": themes,
        "anime_type": None if anime_type == "Any" else anime_type,
        "min_score": min_score,
        "year_from": year_from if use_years else None,
        "year_to": year_to if use_years else None,
    }

    st.divider()

    # --------------------------------------------------
    # Retrieval settings
    # --------------------------------------------------

    with st.expander("Retrieval settings"):
        mode = st.radio("Search", ["hybrid", "dense", "sparse"], horizontal=True)
        rerank = st.toggle("Cross-encoder reranking", value=True)
        k = st.slider("Anime given to the LLM", 3, 10, config.TOP_K)

    settings = {"mode": mode, "rerank": rerank, "k": k}

    st.divider()

    # --------------------------------------------------
    # Ingestion
    # --------------------------------------------------

    st.subheader("Ingestion")

    if st.button(
        "⟳ Index the dataset",
        use_container_width=True,
    ):
        run_ingestion()
        qdrant_status.clear()

    st.caption(qdrant_status())


# --------------------------------------------------
# Main area
# --------------------------------------------------

st.title("Anime RAG")

if not st.session_state.messages:

    st.markdown(
        """
        ### Ask anything about anime

        Get recommendations by **genre**, **theme** or **story**, look up an anime,
        or ask for rankings and counts. Answers come from the top 15 000 anime of
        MyAnimeList and always cite their sources.
        """
    )

    columns = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        if columns[i % 2].button(example, key=f"example_{i}", use_container_width=True):
            st.session_state.pending_prompt = example
            st.rerun()

# --------------------------------------------------
# Messages
# --------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant":
            render_details(message)
            render_sources(message.get("sources"))

# --------------------------------------------------
# Chat input
# --------------------------------------------------

prompt = st.chat_input("Ask something about anime...") or st.session_state.pending_prompt
st.session_state.pending_prompt = None

if prompt:

    if st.session_state.current_chat is None or not st.session_state.chats:
        new_chat()

    chat = st.session_state.chats[st.session_state.current_chat]
    if chat["title"] == "New chat":
        chat["title"] = prompt[:28] + ("…" if len(prompt) > 28 else "")

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]

    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    # --------------------------------------------------
    # Call the RAG backend (LangGraph)
    # --------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner("Searching anime..."):

            try:
                result = ask_anime_question(
                    question=prompt,
                    history=history,
                    filters=filters,
                    settings=settings,
                )
            except Exception as e:
                result = {
                    "answer": f"⚠️ Something went wrong: `{str(e)[:200]}`\n\n"
                              "Check that Qdrant is running, the dataset is indexed and GROQ_API_KEY is set.",
                    "sources": [],
                }

        st.markdown(result["answer"])
        render_details(result)
        render_sources(result.get("sources"))

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result.get("sources", []),
        "intent": result.get("intent"),
        "search_query": result.get("search_query"),
        "filters": result.get("filters"),
        "relaxed": result.get("relaxed", False),
    })

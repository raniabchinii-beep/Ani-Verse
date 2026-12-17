# 🎌 Anime RAG

An anime assistant built on the **top 15 000 anime of MyAnimeList** ([Kaggle dataset](https://www.kaggle.com/datasets/quanthan/top-15000-ranked-anime-dataset-update-to-32025)).
Ask for recommendations by **genre, theme or story**, look up an anime, or ask for rankings and counts. Every answer cites the anime it comes from.

Built with the same stack and the same step-by-step approach as the AI Engineering course labs:
**LangChain + LangGraph · Qdrant · HuggingFace embeddings + BM25 · cross-encoder reranking · Groq · RAGAS · Streamlit**.

## Mandatory features

| Requirement | Where |
|---|---|
| **Document management**: RAG, metadata, citations, documentation | `src/ingesting.py` (chunking, 20+ metadata fields, hash + deterministic ids), `src/retrieval.py` (hybrid search, metadata filters), citations `[1] [2]` + source cards in the UI, this README, `notebooks/01_eda.ipynb` |
| **Tool calling / MCP** | `src/anime_tools.py` (5 tools) → LangChain tools in the LangGraph agent (`src/tools.py`, `src/graph.py`) **and** an MCP server (`src/mcp_server.py`) |
| **LangChain and/or LangGraph** | `src/graph.py`: a LangGraph graph with structured output, conditional routing, a tool-calling loop |
| **Benchmarking** | `evaluation/` + `notebooks/02_retrieval_benchmark.ipynb` (precision, recall, hit rate, MRR) + `notebooks/03_generation_benchmark_ragas.ipynb` (RAGAS) |
| **Web interface** | `app.py` (Streamlit) |

## How it works

```mermaid
graph TD
    Q[User question + chat history] --> A[analyze<br/>LLM, structured output]
    A -->|recommend / lookup| R[retrieve<br/>Qdrant hybrid + metadata filters + reranker]
    R --> G[generate<br/>answer with citations]
    A -->|stats| AG[agent]
    AG <--> T[tools<br/>search_anime, get_anime_details,<br/>top_anime, count_anime, list_genres]
    A -->|chitchat| C[chitchat]
```

1. **analyze**: the LLM rewrites the question in English for the search (query rewriting, lab 13) and extracts **genres, themes, type, minimum score, years** (so *"a good romance movie"* becomes `genres=[Romance] type=Movie min_score=7.5`) and the **intent**.
2. **retrieve**: Qdrant hybrid search (dense + BM25) with the metadata filter → 30 candidates → cross-encoder reranking → one chunk per anime → top 5. If the filters are too strict and nothing is found, they are relaxed and the answer says so.
3. **generate**: the LLM answers **only** from the retrieved anime and cites them with `[n]`.
4. Rankings and counts (*"top 5 sports anime"*, *"how many isekai?"*) go to a **tool-calling agent**: a semantic search cannot count or sort, a tool can.

The sidebar filters of the app are *added* to what the assistant understands from the sentence.

## Project structure

```
anime-rag/
├── app.py                          # Streamlit UI
├── docker-compose.yml              # Qdrant
├── data/top_15000_anime.csv
├── src/
│   ├── config.py                   # models, collection name, chunk size...
│   ├── data.py                     # loading + cleaning (decisions from the EDA)
│   ├── ingesting.py                # chunking -> embeddings -> Qdrant
│   ├── retrieval.py                # dense/sparse/hybrid, filters, reranking, dedupe
│   ├── anime_tools.py              # the tools (plain python functions)
│   ├── tools.py                    # ... as LangChain tools
│   ├── mcp_server.py               # ... as an MCP server
│   ├── graph.py                    # the LangGraph graph
│   └── chat.py                     # backend entry point used by the UI
├── evaluation/
│   ├── 01_generate_questions.py    # builds the benchmark (questions + ground truth)
│   └── metrics.py                  # precision, recall, hit rate, MRR
├── notebooks/
│   ├── 01_eda.ipynb                # exploratory data analysis
│   ├── 02_retrieval_benchmark.ipynb
│   └── 03_generation_benchmark_ragas.ipynb
└── tests/test_offline.py           # no API key, no docker needed
```

## Setup

Python 3.10+.

```bash
pip install -r requirements.txt
cp .env .env          # then put your GROQ_API_KEY inside
```

1. Open Docker and start Qdrant: `docker compose up -d` (dashboard: http://localhost:6333/dashboard)
2. Index the dataset (a few minutes on CPU, run once): `python -m src.ingesting`
   The CSV is hashed: running it again does nothing unless the file changed.
3. Launch the app: `streamlit run app.py`

### Evaluation

```bash
python evaluation/01_generate_questions.py     # 40 description + 20 recommendation questions
```
Then run `notebooks/02_retrieval_benchmark.ipynb` and `notebooks/03_generation_benchmark_ragas.ipynb`.
The RAGAS notebook uses `N_PER_TYPE = 5` to stay under the Groq request limits: increase it when you can.

### MCP server

```bash
python -m src.mcp_server                                   # stdio
npx @modelcontextprotocol/inspector python -m src.mcp_server   # to test the tools in a browser
```
`search_anime` needs Qdrant running; the four other tools only need the CSV.

### Tests

```bash
python tests/test_offline.py        # or: python -m pytest tests -q
```
Checks the cleaning, chunking, Qdrant filters (in memory), deduplication, and the routing of the graph (stub LLM).

## Design decisions (from the EDA)

| Finding | Decision |
|---|---|
| 10 % of the dataset is adult content (Hentai / Erotica / Rx) | not indexed (`INCLUDE_ADULT` in `config.py`) |
| 3.4 % of the anime have no synopsis | dropped: nothing to embed |
| Median synopsis: 430 characters (11 % above 1 000) | chunks of 1000 / overlap 100; **89 % of the anime = 1 chunk**, a header (title, type, genres, themes) is repeated in every chunk, and chunks are deduplicated per anime after retrieval |
| Closed vocabulary of 19 genres + 52 themes | stored as **lists** in Qdrant, exact filters, vocabulary given to the LLM, free text mapped to it |
| A semantic search ignores scores | `min_score` filter + `top_anime` tool |
| Year exists only for TV anime | optional filter |

### Metadata stored with every chunk

`anime_id, title, name, genres[], themes[], demographics[], studios[], type, episodes, score, year, season, source, rating, rank, popularity, members, url, image_url, file_hash, chunk`

## Limits and ideas

- The embedding model (`all-MiniLM-L6-v2`) is English: other languages work thanks to the query rewriting in `analyze`. A multilingual embedding model (change `DENSE_MODEL`, re-index) would remove that step.
- Sequels share almost the same synopsis: a description can legitimately match several seasons. The benchmark avoids sequel titles.
- Scores of anime with few votes are less reliable (a third have fewer than 1 000).
- Ideas: "similar to X" using the embedding of X itself, user profile / watched list, evaluate the `analyze` node (are the right filters extracted?).

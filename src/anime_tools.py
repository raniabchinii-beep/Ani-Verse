"""The tools of the assistant, written as PLAIN python functions.

The docstring is what the model reads to decide when to call a tool (lab 08), so write it well.
These same functions are used twice:
  * src/tools.py       -> wrapped as LangChain tools (tool calling inside LangGraph)
  * src/mcp_server.py  -> exposed through MCP (usable from Claude Desktop, MCP Inspector...)
"""
from src.data import GENRE_ALIASES, filter_dataframe, load_anime, normalize_values, vocabulary


def _card(row) -> str:
    year = f", {int(row.year)}" if row.year == row.year else ""
    eps = f", {int(row.episodes)} ep" if row.episodes == row.episodes else ""
    return (f"{row.title} (anime_id: {row.anime_id}) | {row.type}{year}{eps} | score {row.score} | "
            f"genres: {', '.join(row.genres_list) or 'n/a'} | {row.anime_url}")


def _clean(genre: str, themes: str = ""):
    v = vocabulary()
    return (normalize_values([genre], v["genres"], GENRE_ALIASES) if genre else [],
            normalize_values([themes], v["themes"]) if themes else [])


def search_anime(query: str, genres: list[str] | None = None, themes: list[str] | None = None,
                 anime_type: str = "", min_score: float = 0, k: int = 5) -> str:
    """Semantic search in the anime synopses (hybrid dense + BM25, reranked).
    Use it to RECOMMEND anime or to find an anime from a description of its story.
    query: short English description of what the user wants.
    genres: exact genres to require (e.g. ['Romance', 'Comedy']).
    themes: exact themes to require (e.g. ['Isekai', 'School']).
    anime_type: one of TV, Movie, OVA, ONA, Special, TV Special (empty = any).
    min_score: minimum MyAnimeList score (0 = no limit)."""
    from src.retrieval import build_filter, format_context, retrieve   # lazy: needs Qdrant
    v = vocabulary()
    flt = build_filter(
        genres=normalize_values(genres, v["genres"], GENRE_ALIASES),
        themes=normalize_values(themes, v["themes"]),
        anime_type=anime_type if anime_type in v["types"] else None,
        min_score=min_score,
    )
    docs = retrieve(query, k=k, flt=flt)
    return format_context(docs) if docs else "No anime found for these criteria."


def get_anime_details(title: str) -> str:
    """Return the full record of one anime from its title (English or Japanese):
    score, rank, genres, studios, episodes, year and synopsis."""
    df = load_anime()
    t = title.strip().lower()
    exact = df[(df["title"].str.lower() == t) | (df["name"].str.lower() == t)]
    found = exact if not exact.empty else df[
        df["title"].str.lower().str.contains(t, regex=False) | df["name"].str.lower().str.contains(t, regex=False)]
    if found.empty:
        return f"No anime found with the title '{title}'."
    row = found.sort_values("popularity").iloc[0]      # most popular match
    return (f"{_card(row)}\nrank: {row['rank']} | popularity: {row.popularity} | members: {row.members}\n"
            f"studios: {', '.join(row.studios_list) or 'n/a'} | source: {row.source} | rating: {row.rating}\n"
            f"themes: {', '.join(row.themes_list) or 'n/a'}\nsynopsis: {row.synopsis}")


def top_anime(genre: str = "", theme: str = "", anime_type: str = "", year_from: int = 0,
              year_to: int = 0, n: int = 10) -> str:
    """Ranking: the best anime (highest MyAnimeList score) for a genre / theme / type / period.
    Use it for questions like 'best action anime of 2020' or 'top 5 romance movies'."""
    genres, themes = _clean(genre, theme)
    df = filter_dataframe(load_anime(), genres=genres, themes=themes, anime_type=anime_type or None,
                          year_from=year_from, year_to=year_to)
    if df.empty:
        return "No anime matches these criteria."
    top = df.sort_values("score", ascending=False).head(min(n, 20))
    return "\n".join(f"{i}. {_card(r)}" for i, r in enumerate(top.itertuples(), start=1))


def count_anime(genre: str = "", theme: str = "", anime_type: str = "", min_score: float = 0,
                year_from: int = 0, year_to: int = 0) -> str:
    """Count the anime of the database matching optional filters
    (genre, theme, type, minimum score, period). Also gives their average score."""
    genres, themes = _clean(genre, theme)
    df = filter_dataframe(load_anime(), genres=genres, themes=themes, anime_type=anime_type or None,
                          min_score=min_score, year_from=year_from, year_to=year_to)
    if df.empty:
        return "0 anime match."
    return f"{len(df)} anime match. Average score: {df['score'].mean():.2f}."


def list_genres() -> str:
    """List the genres, themes and types that can be used as filters."""
    v = vocabulary()
    return (f"genres: {', '.join(v['genres'])}\nthemes: {', '.join(v['themes'])}\n"
            f"types: {', '.join(v['types'])}")


ALL_TOOLS = [search_anime, get_anime_details, top_anime, count_anime, list_genres]

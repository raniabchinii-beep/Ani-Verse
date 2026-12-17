"""Build the benchmark  ->  evaluation/questions.jsonl     (run from the project root)

    python evaluation/01_generate_questions.py

Two kinds of questions, with their ground truth (what lab 05 does with 01_generate_questions + 02_building_qrels):

  description    an LLM writes the question of someone who forgot the title and describes the story.
                 relevant_ids = [the anime_id it was written from]
  recommendation "Recommend a Romance Comedy anime with a score above 7.5". Template, no LLM.
                 relevant_ids = ALL the anime of the dataset that satisfy the criteria

The reference `answer` is what RAGAS compares the generated answer with.
"""
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pydantic import BaseModel

from src import config
from src.data import filter_dataframe, load_anime

OUTPUT_FILE = Path(__file__).resolve().parent / "questions.jsonl"
N_DESCRIPTION = 40
N_RECOMMENDATION = 20
SEED = 42

SEQUEL = r"Season|\dnd|\drd|\dth|Part \d|Final|Movie \d|\b(?:II|III|IV|V|VI)\b|: The Movie"


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())        # same trick as lab 05


# ---------------------------------------------------------------- description questions (LLM)
class Question(BaseModel):
    question: str


PROMPT = '''
You are creating a benchmark to evaluate an anime search engine.

Write ONE question from a user who forgot the title of the anime below and describes its story.

Rules:
- NEVER write the title of the anime, nor its translation.
- Use one or two precise plot details from the synopsis, in your own words.
- Do not describe the genre only: the question must identify this anime.
- Start like "What is the anime where ..." or "I'm looking for an anime in which ...".

Answer ONLY with JSON in this format:
{{"question": "..."}}

Title: {title}
Genres: {genres}
Synopsis: {synopsis}
'''


def sample_description_anime(df, n=N_DESCRIPTION, seed=SEED):
    """Popular anime with a real synopsis, no sequels (their synopses are almost identical)."""
    title = df["title"] + " " + df["name"]
    pool = df[(df["type"].isin(["TV", "Movie"])) & (df["synopsis"].str.len() >= 250)
              & (df["popularity"] <= 4000) & ~title.str.contains(SEQUEL, regex=True)]
    return pool.sample(n=min(n, len(pool)), random_state=seed)


def make_description_questions(df, start_id=1):
    from langchain_groq import ChatGroq
    llm = ChatGroq(model=config.LLM_MODEL, temperature=0)
    structured_llm = llm.with_structured_output(Question, method="json_mode")   # as in lab 05

    out = []
    for row in sample_description_anime(df).itertuples():
        try:
            q = structured_llm.invoke(PROMPT.format(title=row.title, genres=", ".join(row.genres_list),
                                                    synopsis=row.synopsis))
        except Exception as e:               # one bad LLM answer must not stop the run
            print("  Skipped:", row.title, "->", str(e)[:80])
            continue
        if normalize(row.title) in normalize(q.question) or normalize(row.name) in normalize(q.question):
            print("  Rejected (title leaked):", q.question)
            continue
        out.append({
            "query_id": f"Q{start_id + len(out):03d}",
            "type": "description",
            "question": q.question,
            "answer": f"The anime is {row.title} ({row.type}), a {'/'.join(row.genres_list)} anime.",
            "relevant_ids": [int(row.anime_id)],
            "filters": {},
        })
        print("  Added:", q.question)
    return out


# ---------------------------------------------------------------- recommendation questions (template)
def make_recommendation_questions(df, start_id=1, n=N_RECOMMENDATION, seed=SEED):
    rng = random.Random(seed)
    top_genres = ["Action", "Adventure", "Comedy", "Drama", "Fantasy", "Horror", "Mystery",
                  "Romance", "Sci-Fi", "Slice of Life", "Sports", "Supernatural", "Suspense"]
    seen, out = set(), []

    while len(out) < n:
        genres = sorted(rng.sample(top_genres, rng.choice([1, 2, 2])))
        anime_type = rng.choice(["", "", "TV", "Movie"])
        min_score = rng.choice([7.0, 7.5, 8.0])
        key = (tuple(genres), anime_type, min_score)
        matches = filter_dataframe(df, genres=genres, anime_type=anime_type or None, min_score=min_score)
        if key in seen or len(matches) < 10:          # a criterion nobody satisfies is not a good test
            continue
        seen.add(key)

        kind = {"TV": "TV series", "Movie": "movie", "": "anime"}[anime_type]
        wanted = " and ".join(genres).lower()
        article = "an" if wanted[0] in "aeiou" else "a"
        question = f"Recommend me {article} {wanted} {kind} with a score above {min_score}."
        examples = ", ".join(matches.sort_values("score", ascending=False)["title"].head(3))
        out.append({
            "query_id": f"Q{start_id + len(out):03d}",
            "type": "recommendation",
            "question": question,
            "answer": f"Any {'/'.join(genres)} {kind} with a score of at least {min_score}, for example {examples}.",
            "relevant_ids": [int(i) for i in matches["anime_id"]],
            "filters": {"genres": genres, "anime_type": anime_type or None, "min_score": min_score},
        })
    return out


if __name__ == "__main__":
    df = load_anime()
    print("Description questions (LLM)...")
    questions = make_description_questions(df)
    print("Recommendation questions (template)...")
    questions += make_recommendation_questions(df, start_id=len(questions) + 1)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in questions:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"{len(questions)} questions saved in {OUTPUT_FILE}")

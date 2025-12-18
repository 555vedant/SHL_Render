import pandas as pd
import json
import google.generativeai as genai

from recommender.lexical_retrieve import retrieve
from recommender.intent_llm import extract_intent

# 🔴 PUT YOUR API KEY DIRECTLY HERE
genai.configure(api_key="PASTE_YOUR_GOOGLE_API_KEY_HERE")

# Load CSV ONCE (safe)
df = pd.read_csv("data/shl_catalog.csv").fillna("")


def recommend(query: str, useLLM: bool = False):
    intent = {}

    # ---- LLM #1: intent extraction ----
    if useLLM:
        try:
            intent = extract_intent(query)
        except Exception:
            intent = {}

    # ---- Query augmentation ----
    augmented_query = query
    if useLLM and intent:
        augmented_query += " " + " ".join(
            intent.get("hard_skills", []) +
            intent.get("soft_skills", [])
        )

    # ---- Retrieval (lexical) ----
    candidate_indices = retrieve(df, augmented_query, k=30)
    candidates_df = df.iloc[candidate_indices].copy()

    # ---- Duration constraint ----
    if "minute" in query.lower():
        durations = (
            candidates_df["duration"]
            .str.extract(r"(\d+)")
            .astype(float)[0]
            .fillna(999)
        )
        candidates_df = candidates_df[durations <= 45]

    # ---- Balance hard & soft ----
    hard = candidates_df[candidates_df["test_type"].str.contains("K", na=False)]
    soft = candidates_df[candidates_df["test_type"].str.contains("P|C", na=False)]

    final_df = pd.concat([hard.head(3), soft.head(2)]).head(5)

    # ---- LLM #2: reranking (optional) ----
    if useLLM and not final_df.empty:
        try:
            llm_candidates = final_df[
                ["name", "url", "description", "test_type"]
            ].to_dict("records")

            prompt = f"""
            You are selecting the most relevant SHL assessments.

            User query:
            {query}

            Assessments:
            {json.dumps(llm_candidates, indent=2)}

            Return ONLY a JSON array of URLs in ranked order.
            """

            model = genai.GenerativeModel("gemini-flash-latest")
            response = model.generate_content(prompt)
            selected_urls = json.loads(response.text)

            final_df = (
                final_df.set_index("url")
                .loc[[u for u in selected_urls if u in final_df["url"].values]]
                .reset_index()
            )
        except Exception:
            pass

    # ---- Final response ----
    results = []
    for _, row in final_df.iterrows():
        duration = row["duration"]
        if not duration or str(duration).upper() == "N/A":
            duration = "Variable"

        results.append({
            "assessment_name": row["name"],
            "assessment_url": row["url"],
            "description": row["description"],
            "test_type": row["test_type"],
            "duration": duration,
            "remote_support": row["remote_support"],
            "adaptive_support": row["adaptive_support"]
        })

    return results
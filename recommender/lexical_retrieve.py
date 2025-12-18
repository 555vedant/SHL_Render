import re

def tokenize(text: str):
    return set(re.findall(r"[a-zA-Z]+", text.lower()))

def retrieve(df, query, k=20):
    q_tokens = tokenize(query)

    scored = []
    for idx, row in df.iterrows():
        text = f"{row['name']} {row['description']} {row['test_type']}"
        doc_tokens = tokenize(text)
        score = len(q_tokens & doc_tokens)

        if score > 0:
            scored.append((idx, score))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [idx for idx, _ in scored[:k]]

import google.generativeai as genai
import json

genai.configure(api_key="AIzaSyAjY7is2jjPzxxAmGfvwDIuWPpAGzDyOBM")

def extract_intent(query: str):
    prompt = f"""
    Extract hiring intent from this query.
    Return JSON with keys: hard_skills, soft_skills.

    Query:
    {query}
    """

    model = genai.GenerativeModel("gemini-flash-latest")
    response = model.generate_content(prompt)

    return json.loads(response.text)

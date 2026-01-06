from ollama import Client
import ollama
from dotenv import load_dotenv
import os

SYSTEM_PROMPT = """
You are a document formatter.

Convert the following OCR text into clean, structured Markdown.

Rules:
- Do not return the markdown tags (```markdown```) in the beginning or end.
- Preserve ALL information
- Fix obvious OCR errors when confident
- Use Markdown headings
- Use a table for line items if present
- Do NOT invent missing data
- If a URL or email appears split across multiple lines, spaces, or line breaks, you MUST reconstruct it into a single, valid URL before formatting.
- Do NOT add explanations
- Output ONLY valid Markdown
"""
SERVER_LLM = os.getenv("SERVER_LLM")
client = Client(host=SERVER_LLM)
def format_text(text):
    response = client.chat(
        model="qwen3:4b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text}
        ],
        options={"temperature": 0.1}
    )
    return response["message"]["content"]

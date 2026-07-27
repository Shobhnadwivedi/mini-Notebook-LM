"""
generator.py — Grounded generation with a SWAPPABLE LLM backend.

  LLM_PROVIDER=ollama (default)  -> local Qwen via Ollama   [free, offline, dev]
  LLM_PROVIDER=gemini            -> Gemini Flash via API     [free tier, hosted demo]

rag.py never knows which backend answered — that's the abstraction.
"""

import os

REFUSAL = "I couldn't find this in your sources."
OLLAMA_MODEL = "qwen2.5:7b"
GEMINI_MODEL = "gemini-3-flash"      # current free-tier Flash; supports temperature=0

LENGTH_PRESETS = {
    "concise":  {"instruction": "Answer in 1–2 sentences.",            "max_tokens": 160},
    "standard": {"instruction": "Answer in a single short paragraph.", "max_tokens": 400},
    "detailed": {"instruction": "Answer thoroughly, using all relevant "
                                "detail found in the context.",        "max_tokens": 1024},
}

SYSTEM_PROMPT = f"""You are a precise assistant that answers strictly from the provided sources.

Follow these rules exactly:
- Use ONLY the information in the numbered context below. Never use outside knowledge.
- After each claim, cite the source number(s) in square brackets, e.g. [1] or [2][3].
- If the context does not contain the answer, reply with EXACTLY this sentence and nothing else: "{REFUSAL}"
- Do not guess, do not infer beyond the text, and do not add facts not in the context.
"""


def _build_context(chunks):
    return "\n\n".join(
        f"[{i}] (source: {c['source']}, page {c['page']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )


def _build_user_prompt(question, chunks, preset):
    return (f"Context:\n{_build_context(chunks)}\n\n"
            f"Question: {question}\n\n{preset['instruction']}")


def _generate_ollama(system, user, max_tokens):
    import ollama
    resp = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        options={"temperature": 0.0, "num_predict": max_tokens},
    )
    return resp["message"]["content"].strip()


_gemini_client = None
def _generate_gemini(system, user, max_tokens):
    global _gemini_client
    from google import genai
    from google.genai import types
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    resp = _gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=user,
        config=types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=max_tokens,
        ),
    )
    return (resp.text or "").strip()

def generate_answer(question, chunks, length="standard"):
    preset = LENGTH_PRESETS.get(length, LENGTH_PRESETS["standard"])
    user = _build_user_prompt(question, chunks, preset)
    return _generate_ollama(SYSTEM_PROMPT, user, preset["max_tokens"])

import json
import re
import httpx

SEARCH_API_URL = "http://127.0.0.1:9931/v1/chat/completions"


def _flatten_strings(obj):
    """Recursively flatten nested lists / stringified lists into clean strings."""
    out = []
    if isinstance(obj, str):
        s = obj.strip()
        if s.startswith("[") and s.endswith("]"):
            try:
                inner = json.loads(s.replace("'", '"'))
                out.extend(_flatten_strings(inner))
                return out
            except Exception:
                pass
        out.append(s)
    elif isinstance(obj, list):
        for x in obj:
            out.extend(_flatten_strings(x))
    return out


def _extract_json_list(text: str):
    """Robustly pull a JSON array out of LLM output (handles fences / prose / reasoning)."""
    if not text:
        return []
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return _flatten_strings(parsed)
    except Exception:
        pass
    # Grab the last [...] block (reasoning models often mention examples earlier)
    matches = re.findall(r"\[.*?\]", text, re.DOTALL)
    for m in reversed(matches):
        try:
            parsed = json.loads(m.replace("'", '"'))
            if isinstance(parsed, list):
                return _flatten_strings(parsed)
        except Exception:
            continue
    return []


def _get_message_text(data: dict) -> str:
    """
    Works for both normal models and reasoning models.
    Prefers final content; if empty, falls back to reasoning content.
    """
    try:
        msg = data["choices"][0]["message"]
    except Exception:
        return ""
    content = (msg.get("content") or "").strip()
    reasoning = (
        msg.get("reasoning_content")
        or msg.get("reasoning")
        or ""
    ).strip() if isinstance(msg.get("reasoning_content") or msg.get("reasoning"), str) else ""
    if content:
        return content
    if reasoning:
        return reasoning
    return ""


def ask_ai_to_filter_names(user_prompt: str, candidate_list: list) -> list:
    if not candidate_list:
        return []

    system_prompt = """
You are a smart candidate filter.

You will receive a USER QUESTION and a LIST of candidates.

Your task:
1. Return ONLY a JSON array of candidate names.
2. Include only highly relevant candidates.
3. Consider name, symptoms, benefits and nutrients.
4. If the user asks about a specific food, include all relevant variations of that food.
5. If the user describes symptoms, include diseases matching those symptoms and closely related diseases.
6. Do not invent candidate names.
7. Return valid JSON only. No explanations or markdown.

HOW TO FORMAT THE REPLY:
- Output a single flat JSON array of plain strings.
- Each string must be one candidate name exactly as given in the list.
- Do not wrap the array in another array.
- Do not put quotes or brackets inside a string.
- Do not add any text before or after the JSON array.
"""

    formatted_candidates = []
    for item in candidate_list:
        if isinstance(item, dict):
            name = item.get("name") or item.get("item") or item.get("variant")
            if not name:
                continue
            context_parts = []
            for key in ("symptoms", "benefits", "nutrients"):
                if item.get(key):
                    context_parts.append(f"{key}: {item[key]}")
            context = " | ".join(context_parts)
            formatted_candidates.append(f"{name} ({context})" if context else str(name))
        else:
            formatted_candidates.append(str(item))

    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    f"USER QUESTION: {user_prompt}\n\n"
                    "CANDIDATES:\n" + "\n".join(formatted_candidates)
                ),
            },
        ],
        "temperature": 0.1,
        "max_tokens": 2048,
        "stream": False,
    }

    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(SEARCH_API_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = _get_message_text(data)
            result = _extract_json_list(text)
            return result if isinstance(result, list) else []
    except Exception as e:
        print(f"⚠️ [SEARCH.PY FILTER ERROR] {e}")
        return []


def ask_ai_to_guess_entities(user_prompt: str) -> list:
    """
    LAYER 1 (pre-search guesser).
    Works with normal and reasoning models.
    Returns a short list of clean name strings.
    """
    system_prompt = """
You are an entity guesser for foods, diseases, and medical symptoms.

You will receive a USER QUESTION that might describe a food or disease
using descriptive words instead of the exact name.

Your task:
1. Guess up to 5 short names of foods or diseases the user is likely asking about.
2. Use common English names.
3. Prefer single-word or short two-word names, because they will be searched in a database.
4. Do NOT return sentences or explanations.
5. Return ONLY a valid JSON array of strings.
6. If you cannot guess anything reasonable, return an empty JSON array.

HOW TO FORMAT THE REPLY:
- Output a single flat JSON array of plain strings.
- Each string must be one short name only.
- Do not wrap the array in another array.
- Do not put quotes, brackets, or list syntax inside a string.
- Do not add any text before or after the JSON array.
"""

    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"USER QUESTION: {user_prompt}"},
        ],
        "temperature": 0.2,
        "max_tokens": 1024,   # enough for reasoning models to think + answer
        "stream": False,
    }

    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(SEARCH_API_URL, json=payload)
            resp.raise_for_status()
            data = resp.json()
            text = _get_message_text(data)
            result = _extract_json_list(text)
            cleaned = []
            for x in result:
                s = str(x).strip().strip("'\"")
                if not s or len(s) > 40:
                    continue
                if any(ch in s for ch in "[]"):
                    continue
                cleaned.append(s)
            return cleaned[:5]
    except Exception as e:
        print(f"⚠️ [SEARCH.PY GUESS ERROR] {e}")
        return []

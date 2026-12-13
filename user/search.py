import json
import httpx

SEARCH_API_URL = "http://localhost:3001/api/v1/workspace/search/chat"
API_KEY = "KJ8NKJ9-KD84RN8-KM8E54F-HFHVJVR"

def ask_ai_to_filter_names(user_prompt: str, candidate_list: list) -> list:
    if not candidate_list:
        return []

    system_prompt = (
        "You are a smart filter. I will give you a USER QUESTION and a LIST of candidates. "
        "Your job is to return a JSON list of strings containing ONLY the names of the candidates that are highly relevant to the user's question.\n"
        "Look at the 'name', 'symptoms', 'benefits', and 'nutrients' of each candidate. "
        "If the user is asking about a specific food (e.g., 'dosa'), keep ALL types of that food (e.g., 'onion dosa', 'masala dosa'). "
        "If the user describes medical symptoms (e.g., 'yellow eyes'), keep diseases that match those symptoms. Also include any diseases that are related to the user's question.\n"
    )

    formatted_candidates = []
    for item in candidate_list:
        if isinstance(item, dict):
            # Get the main name
            name = item.get("name") or item.get("item") or item.get("variant")
            if not name: continue
            
            # Build the context string with whatever data is available
            context_parts = []
            if item.get("symptoms"): context_parts.append(f"Symptoms: {item['symptoms']}")
            if item.get("benefits"): context_parts.append(f"Benefits: {item['benefits']}")
            if item.get("nutrients"): context_parts.append(f"Nutrients: {item['nutrients']}")
            
            context_str = " | ".join(context_parts)
            formatted_candidates.append(f"{name} ({context_str})" if context_str else name)
        else:
            formatted_candidates.append(str(item))

    payload = {
        "message": f"{system_prompt}\n\nUSER QUESTION: {user_prompt}\n\nCANDIDATES:\n" + "\n".join(formatted_candidates),
        "mode": "chat",
        "stream": False
    }
    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

    try:
        with httpx.Client(timeout=15.0) as client:
            resp = client.post(SEARCH_API_URL, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            text = data.get("textResponse", "[]").strip()
            
            if text.startswith("```json"): text = text[7:]
            if text.endswith("```"): text = text[:-3]
            
            return json.loads(text.strip())
    except Exception as e:
        print(f"⚠️ [SEARCH.PY ERROR] {e}")
        return []
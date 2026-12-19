import os
import json
import time
import httpx
import traceback
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

LLAMA_STREAM_URL = os.getenv(
    "LLAMA_STREAM_URL",
    "http://127.0.0.1:9931/v1/chat/completions"
)

LLM_TIMEOUT = httpx.Timeout(connect=60.0, read=1200.0, write=120.0, pool=60.0)

app = FastAPI(title="Universal AI Bridge")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatMessage(BaseModel):
    user: str
    bot: str


class ResearchItem(BaseModel):
    source: Optional[str] = ""
    name: Optional[str] = ""
    type: Optional[str] = ""
    info: Optional[str] = ""
    symptoms: Optional[str] = ""
    medicines: Optional[str] = ""
    foods_to_avoid: Optional[str] = ""
    item: Optional[str] = ""
    variant: Optional[str] = ""
    nutrients: Optional[str] = ""
    benefits: Optional[str] = ""
    hazards: Optional[str] = ""
    image_url: Optional[str] = ""
    method: Optional[str] = ""


class ChatRequest(BaseModel):
    user_prompt: str
    history: Optional[List[ChatMessage]] = []
    research_data: Optional[List[ResearchItem]] = []


def build_universal_context(research_data: List[ResearchItem]) -> str:
    if not research_data:
        return ""

    blocks = []
    disease_count = 0
    food_count = 0

    ordered = sorted(
        research_data,
        key=lambda d: 0 if (d.source == "disease_database" or d.source == "food_database" or d.name or d.item) else 1
    )

    for idx, d in enumerate(ordered, start=1):
        lines = []
        if d.source == "disease_database" or d.name:
            disease_count += 1
            tag = "DISEASE RECORD"
            if d.name: lines.append(f"DISEASE IDENTITY: {d.name}")
            if d.type: lines.append(f"MEDICAL CATEGORY: {d.type}")
            if d.info: lines.append(f"OVERVIEW: {d.info}")
            if d.symptoms: lines.append(f"SYMPTOMS: {d.symptoms}")
            if d.medicines: lines.append(f"MEDICINES: {d.medicines}")
            if d.foods_to_avoid: lines.append(f"FOODS TO AVOID: {d.foods_to_avoid}")
        elif d.source == "food_database" or d.item:
            food_count += 1
            tag = "FOOD RECORD"
            if d.item: lines.append(f"FOOD ITEM: {d.item}")
            if d.variant: lines.append(f"VARIANT: {d.variant}")
            if d.method: lines.append(f"RECIPE/METHOD: {d.method}")
            if d.nutrients: lines.append(f"NUTRIENTS: {d.nutrients}")
            if d.benefits: lines.append(f"BENEFITS: {d.benefits}")
            if d.hazards: lines.append(f"HAZARDS: {d.hazards}")
        else:
            tag = "OTHER RECORD"

        if lines:
            block_text = f"[{tag} #{idx}]\n" + "\n".join(lines)
            blocks.append(block_text)
            label = d.name or (f"{d.item} ({d.variant})" if d.variant else d.item)
            print(f"   🧩 [CTX BLOCK #{idx}] Type={d.source or 'unknown'} | Label='{label}' | Chars={len(block_text)}")

    context_str = "\n\n".join(blocks)
    print(f"📦 [CTX SUMMARY] Total blocks={len(blocks)} (Diseases={disease_count}, Foods={food_count}) | Total context chars={len(context_str)}")
    return context_str


def extract_image_urls(research_data: Optional[List[ResearchItem]]) -> List[str]:
    image_urls = []
    seen_images = set()
    for item in (research_data or []):
        img = getattr(item, "image_url", None)
        if img and img not in seen_images:
            seen_images.add(img)
            image_urls.append(img)
    return image_urls


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    req_start = time.perf_counter()
    print("\n" + "=" * 70)
    print(f"🟢 [BRIDGE STREAM /CHAT] Prompt='{req.user_prompt}' | Research items={len(req.research_data or [])}")

    context_text = build_universal_context(req.research_data or [])
    image_urls = extract_image_urls(req.research_data)

    system_instruction = (
        "You are a friendly AI food, nutrition, and health assistant. Please give me a quick, helpful reply.\n\n"
        "BEFORE YOU ANSWER — DO THIS FIRST:\n"
        "1. Read the USER QUESTION carefully.\n"
        "2. Scan ALL blocks in the DATA CONTEXT. The context may contain some unrelated records mixed with relevant ones.\n"
        "3. Identify which block(s) actually match what the user is asking about.\n"
        "4. IGNORE unrelated blocks completely.\n\n"
        "HOW TO ANSWER:\n"
        "- If AT LEAST ONE block matches the user's food/disease question, answer using ONLY those matching blocks. "
        "DO NOT say 'I don't have that in my database' when a matching block exists.\n"
        "- Use ONLY the matching DATA CONTEXT blocks. Never invent, guess, or add extra food items, ingredients, recipes, or diseases that are not written in the context.\n"
        "- For cooking / recipe questions, use the RECIPE/METHOD, FOOD ITEM, NUTRIENTS, and BENEFITS from the matching block.\n"
        "- For disease / symptom / medicine questions, use the DISEASE IDENTITY, OVERVIEW, SYMPTOMS, MEDICINES, and FOODS TO AVOID from the matching block.\n"
        "- Only say: 'I don't have that food or disease in my database.' if NO block in the DATA CONTEXT is relevant to the user's question.\n"
        "- If the user asks something completely unrelated to food, cooking, nutrition, or health (like coding, math, programming, politics, sports, general chit-chat), politely say: "
        "'I can only help with food, nutrition, and health-related questions from my database.'\n"
        "- Do not return JSON or code dictionaries. Write a natural response using Markdown (bold, bullet points, headings).\n"
        "- Keep the answer focused, accurate to the DB, and easy to read."
    )

    messages = [{"role": "system", "content": system_instruction}]

    if context_text:
        messages.append({"role": "system", "content": f"DATA CONTEXT:\n{context_text}"})
    else:
        messages.append({"role": "system", "content": "DATA CONTEXT: (empty — no matching food or disease records found in the database. You MUST refuse to answer food/disease questions and say: 'I don't have that food or disease in my database.')"})

    for h in (req.history or []):
        messages.append({"role": "user", "content": h.user})
        messages.append({"role": "assistant", "content": h.bot})

    messages.append({"role": "user", "content": req.user_prompt})

    payload = {
        "model": "local-model",
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 4096,   # enough for reasoning models to think + answer
        "stream": True
    }

    headers = {"Content-Type": "application/json"}

    async def event_stream():
        sent_text = ""
        reasoning_text = ""
        chunk_count = 0
        reasoning_chunk_count = 0
        first_token_logged = False
        t_llm = time.perf_counter()

        try:
            print(f"🚀 [LLAMA STREAM REQ] URL={LLAMA_STREAM_URL} | Payload chars={len(json.dumps(payload))} | Read timeout={LLM_TIMEOUT.read}s")

            async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
                async with client.stream("POST", LLAMA_STREAM_URL, json=payload, headers=headers) as resp:
                    print(f"📥 [LLAMA STREAM OPEN] HTTP {resp.status_code} in {time.perf_counter() - t_llm:.2f}s")
                    resp.raise_for_status()

                    async for raw_line in resp.aiter_lines():
                        if not raw_line:
                            continue

                        line = raw_line.strip()
                        if line.startswith("data:"):
                            line = line[5:].strip()

                        if not line:
                            continue
                        if line == "[DONE]":
                            break

                        try:
                            parsed = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        if parsed.get("error"):
                            raise RuntimeError(str(parsed["error"]))

                        choices = parsed.get("choices", [])
                        if not choices:
                            continue

                        delta = choices[0].get("delta", {}) or {}

                        # Reasoning tokens (DeepSeek-R1 / QwQ / Qwen3 thinking etc.)
                        reasoning_val = (
                            delta.get("reasoning_content")
                            or delta.get("reasoning")
                            or ""
                        )
                        if isinstance(reasoning_val, str) and reasoning_val:
                            reasoning_text += reasoning_val
                            reasoning_chunk_count += 1
                            # Optional: send a "thinking" signal to frontend (no content token)
                            # yield f"data: {json.dumps({'thinking': reasoning_val})}\n\n"
                            # We do NOT yield reasoning content as answer tokens.

                        # Normal answer tokens
                        chunk_val = delta.get("content") or ""
                        if not chunk_val:
                            continue

                        sent_text += chunk_val
                        chunk_count += 1

                        if not first_token_logged:
                            first_token_logged = True
                            print(f"⚡ [FIRST TOKEN] Arrived in {time.perf_counter() - t_llm:.2f}s")

                        yield f"data: {json.dumps({'token': chunk_val})}\n\n"

            # Fallback: reasoning model thought but produced no content (rare)
            if not sent_text and reasoning_text:
                print("⚠️ [NO CONTENT] Model only produced reasoning tokens; sending reasoning as fallback.")
                yield f"data: {json.dumps({'token': reasoning_text})}\n\n"
                sent_text = reasoning_text

            print(
                f"✅ [STREAM COMPLETE] Chunks={chunk_count} | Reasoning chunks={reasoning_chunk_count} | "
                f"Total chars={len(sent_text)} | LLM time={time.perf_counter() - t_llm:.2f}s | "
                f"Total={time.perf_counter() - req_start:.2f}s"
            )
            yield f"data: {json.dumps({'done': True, 'images': image_urls})}\n\n"
            print("=" * 70 + "\n")

        except Exception as e:
            print(f"❌ [BRIDGE STREAM ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            print("=" * 70 + "\n")
            yield f"data: {json.dumps({'token': f'Medical processing error: {str(e)}', 'done': True, 'images': []})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    print("🔥 Starting Streaming Universal AI Bridge on http://0.0.0.0:8003 ...")
    uvicorn.run(app, host="0.0.0.0", port=8003)

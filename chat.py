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

ANYTHING_LLM_STREAM_URL = os.getenv(
    "ANYTHING_LLM_STREAM_URL",
    "http://localhost:3001/api/v1/workspace/foodie/stream-chat"
)
ANYTHING_LLM_API_KEY = os.getenv(
    "ANYTHING_LLM_API_KEY",
    "KJ8NKJ9-KD84RN8-KM8E54F-HFHVJVR"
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

    for idx, d in enumerate(research_data, start=1):
        lines = []
        if d.source == "disease_database" or d.name:
            disease_count += 1
            if d.name:
                lines.append(f"DISEASE IDENTITY: {d.name}")
            if d.type:
                lines.append(f"MEDICAL CATEGORY: {d.type}")
            if d.info:
                lines.append(f"OVERVIEW: {d.info}")
            if d.symptoms:
                lines.append(f"SYMPTOMS: {d.symptoms}")
            if d.medicines:
                lines.append(f"MEDICINES: {d.medicines}")
            if d.foods_to_avoid:
                lines.append(f"FOODS TO AVOID: {d.foods_to_avoid}")
        elif d.source == "food_database" or d.item:
            food_count += 1
            if d.item:
                lines.append(f"FOOD ITEM: {d.item}")
            if d.variant:
                lines.append(f"VARIANT: {d.variant}")
            if d.method:
                lines.append(f"RECIPE/METHOD: {d.method}")
            if d.nutrients:
                lines.append(f"NUTRIENTS: {d.nutrients}")
            if d.benefits:
                lines.append(f"BENEFITS: {d.benefits}")
            if d.hazards:
                lines.append(f"HAZARDS: {d.hazards}")

        if lines:
            block_text = "\n".join(lines)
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
        "Please give me a quick reply. You are an expert AI medical and nutrition assistant. You will be provided with a DATA CONTEXT. "
        "Your job is to analyze the USER QUESTION and answer it using the DATA CONTEXT. "
        "The context may contain DISEASE data, FOOD data, or BOTH. "
        "If the question is medical, focus on the Disease data. "
        "If the question is about food, focus on the Food data. "
        "If the question combines both (e.g., 'What should I eat for a fever?'), combine the data to give a smart, comprehensive answer. "
        "IMPORTANT: DO NOT return JSON. Do NOT return a dictionary. You must write a natural, conversational response using Markdown formatting (bolding, bullet points, headings). "
        "If the context is empty or irrelevant, politely say 'I don't have enough information on that.'"
    )

    full_message = f"{system_instruction}\n\n"
    if context_text:
        full_message += f"DATA CONTEXT:\n{context_text}\n\n"
    full_message += f"USER QUESTION: {req.user_prompt}"

    payload = {"message": full_message, "mode": "chat"}
    headers = {
        "Authorization": f"Bearer {ANYTHING_LLM_API_KEY}",
        "Content-Type": "application/json"
    }

    async def event_stream():
        sent_text = ""
        chunk_count = 0
        first_token_logged = False
        t_llm = time.perf_counter()

        try:
            print(f"🚀 [ANYTHINGLLM STREAM REQ] URL={ANYTHING_LLM_STREAM_URL} | Payload chars={len(json.dumps(payload))} | Read timeout={LLM_TIMEOUT.read}s")
            async with httpx.AsyncClient(timeout=LLM_TIMEOUT) as client:
                async with client.stream("POST", ANYTHING_LLM_STREAM_URL, json=payload, headers=headers) as resp:
                    print(f"📥 [ANYTHINGLLM STREAM OPEN] HTTP {resp.status_code} in {time.perf_counter() - t_llm:.2f}s")
                    resp.raise_for_status()

                    async for raw_line in resp.aiter_lines():
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if line.startswith("data:"):
                            line = line[5:].strip()
                        if not line or line == "[DONE]":
                            continue

                        try:
                            parsed = json.loads(line)
                        except json.JSONDecodeError:
                            parsed = {"textResponse": line}

                        chunk_val = parsed.get("textResponse") or parsed.get("response") or ""
                        if not chunk_val:
                            continue

                        if chunk_val.startswith(sent_text) and len(chunk_val) >= len(sent_text):
                            delta = chunk_val[len(sent_text):]
                            sent_text = chunk_val
                        else:
                            delta = chunk_val
                            sent_text += delta

                        if delta:
                            chunk_count += 1
                            if not first_token_logged:
                                first_token_logged = True
                                print(f"⚡ [FIRST TOKEN] Arrived in {time.perf_counter() - t_llm:.2f}s")
                            yield f"data: {json.dumps({'token': delta})}\n\n"

            print(f"✅ [STREAM COMPLETE] Chunks={chunk_count} | Total chars={len(sent_text)} | LLM time={time.perf_counter() - t_llm:.2f}s | Total={time.perf_counter() - req_start:.2f}s")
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
import os
import json
import re
import time
import queue
import socket
import threading
import traceback
import httpx
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login as auth_login, logout
from django.contrib.auth.decorators import login_required
from django.views.decorators.cache import never_cache
from django.http import StreamingHttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.base import ContentFile
from django.db.models import Q
from django.core.paginator import Paginator
from asgiref.sync import sync_to_async

from user.models import users, chats, Disease
from items.models import Food
from user.forms import loginform
from .search import ask_ai_to_filter_names

socket.setdefaulttimeout(300.0)

CLIP_PREDICT_URL = os.getenv("CLIP_PREDICT_URL", "http://127.0.0.1:8002/predict_food")
CHAT_ENGINE_URL = os.getenv("CHAT_ENGINE_URL", "http://127.0.0.1:8003/chat")
MAX_AI_CANDIDATES = 12


@never_cache
def log(request):
    form = loginform()
    if request.method == "POST":
        form = loginform(request.POST)
        if form.is_valid():
            email = form.cleaned_data['email'].strip().lower()
            password = form.cleaned_data['passcode']
            user = authenticate(username=email, password=password)
            if user:
                auth_login(request, user)
                return redirect(request.GET.get('next', 'home'))

            from django.contrib.auth.models import User
            if User.objects.filter(username=email).exists():
                form.add_error(None, "Incorrect password.")
                return render(request, 'loginpage.html', {'form': form})

            try:
                from datetime import date
                django_user = User.objects.create_user(username=email, email=email, password=password)
                users.objects.create(user=django_user, name=email, dob=date(2000, 1, 1))
                auth_login(request, django_user)
                return redirect('home')
            except Exception as e:
                form.add_error(None, str(e))

    return render(request, 'loginpage.html', {'form': form})


@login_required
def out(request):
    logout(request)
    return redirect('log')


@never_cache
@login_required
def home(request):
    users.objects.get_or_create(
        user=request.user,
        defaults={"name": request.user.username, "dob": "2000-01-01"}
    )
    return render(request, 'home.html')


@never_cache
@login_required
def chat_page(request):
    uzer = users.objects.get(user=request.user)
    prev_chats = chats.objects.filter(name=uzer.name).order_by('-count')
    return render(request, 'chat.html', {'previous_chats': prev_chats})


@login_required
def flush(request):
    chats.objects.filter(name=users.objects.get(user=request.user).name).delete()
    return redirect('home')


def _persist_chat_record(auth_user, prompt_text: str, bot_text: str, image_tuple: tuple | None = None):
    uzer, _ = users.objects.get_or_create(
        user=auth_user,
        defaults={"name": auth_user.username, "dob": "2000-01-01"}
    )
    last = chats.objects.filter(name=uzer.name).order_by('-count').first()
    next_count = (last.count + 1) if last else 1

    saved_image = None
    if image_tuple:
        fname, raw, _ = image_tuple
        if raw:
            saved_image = ContentFile(raw, name=fname)

    chats.objects.create(
        name=uzer.name,
        count=next_count,
        prompt=prompt_text,
        bot=bot_text,
        image=saved_image
    )
    print(f"💾 [HISTORY SAVED] user={uzer.name} | count={next_count} | prompt={prompt_text!r} | bot_len={len(bot_text or '')}")


@csrf_exempt
@login_required
def save_chat_history(request):
    if request.method == "POST":
        uploaded = request.FILES.get('image')
        img_tuple = None
        if uploaded:
            uploaded.seek(0)
            img_tuple = (uploaded.name or "upload.jpg", uploaded.read(), uploaded.content_type or "image/jpeg")
        _persist_chat_record(
            request.user,
            request.POST.get('prompt', ''),
            request.POST.get('bot', ''),
            img_tuple
        )
        return JsonResponse({'status': 'saved'})
    return JsonResponse({'status': 'failed'})


def error_404(request, exception):
    return render(request, "404.html", status=404)


@never_cache
@login_required
def foods_page(request):
    paginator = Paginator(Food.objects.all().order_by('item'), 12)
    page_obj = paginator.get_page(request.GET.get('page', 1))
    if request.headers.get('x-requested-with') == 'XMLHttpRequest':
        return JsonResponse({
            'foods': [{
                'item': f.item,
                'variant': f.variant or '',
                'nutrients': f.nutrients or 'No nutrition values mapped yet.',
                'benefits': f.benefits or 'No health benefits recorded.',
                'image_url': f.image.url if f.image else ''
            } for f in page_obj],
            'has_next': page_obj.has_next(),
            'next_page_number': page_obj.next_page_number() if page_obj.has_next() else None
        })
    return render(request, 'foods.html', {'page_obj': page_obj})


@never_cache
@login_required
def health_page(request):
    paginator = Paginator(Disease.objects.all().order_by('name'), 12)
    page_obj = paginator.get_page(request.GET.get('page', 1))
    if request.headers.get('x-requested-with') == 'XMLHttpRequest':
        return JsonResponse({
            'diseases': [{
                'name': d.name,
                'type': d.type or 'General',
                'info': d.info or 'No description provided.',
                'symptoms': d.symptoms or 'No tracked symptoms recorded.',
                'medicines': d.medicines or 'Consult a medical professional.',
                'foods_to_avoid': d.f2avoid or 'None specified.'
            } for d in page_obj],
            'has_next': page_obj.has_next(),
            'next_page_number': page_obj.next_page_number() if page_obj.has_next() else None
        })
    return render(request, 'health.html', {'page_obj': page_obj})


def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def _read_uploads_in_memory(uploaded_images) -> list[tuple]:
    prepared = []
    for idx, img in enumerate(uploaded_images):
        img.seek(0)
        raw = img.read()
        if raw:
            prepared.append((
                img.name or f"upload_{idx}.jpg",
                raw,
                img.content_type or "image/jpeg",
            ))
    return prepared


def _predict_foods_from_bytes(prepared_images: list[tuple], top_k: int = 5) -> list[dict]:
    if not prepared_images:
        return []

    multipart_files = [
        ("images", (fname, raw, ctype))
        for fname, raw, ctype in prepared_images
    ]
    print(f"📤 [CLIP REQ] Sending {len(multipart_files)} image(s) -> {CLIP_PREDICT_URL}")
    t0 = time.perf_counter()
    with httpx.Client(timeout=httpx.Timeout(15.0, read=120.0)) as client:
        resp = client.post(CLIP_PREDICT_URL, files=multipart_files)
        resp.raise_for_status()
        data = resp.json()
    print(f"📥 [CLIP RESP] HTTP {resp.status_code} in {time.perf_counter() - t0:.2f}s | results={len(data.get('results', []))}")

    candidates, seen = [], set()
    for img_res in data.get("results", []):
        for pred in img_res.get("predictions", []):
            name = str(pred.get("food_name") or "").strip()
            key = name.lower()
            if name and key not in seen:
                seen.add(key)
                candidates.append({"food_name": name, "confidence": pred.get("confidence")})
                if len(candidates) >= top_k:
                    return candidates
    return candidates


@csrf_exempt
@login_required
async def start_chat(request):
    flow_start = time.perf_counter()
    user_prompt = request.POST.get("prompt", "").strip()
    raw_images = request.FILES.getlist("image")
    prepared_images = await sync_to_async(_read_uploads_in_memory)(raw_images)
    first_image_tuple = prepared_images[0] if prepared_images else None
    auth_user = await request.auser()

    print("\n" + "=" * 70)
    print(f"🟢 [START_CHAT] user={auth_user.username} | images={len(prepared_images)} | prompt={user_prompt!r}")

    event_queue: queue.Queue = queue.Queue()
    SENTINEL = object()

    def push_sse(payload: dict):
        event_queue.put_nowait(_sse_event(payload))

    def emit_step(name: str, msg: str, extra: dict | None = None):
        elapsed = time.perf_counter() - flow_start
        print(f"📡 [STEP +{elapsed:.2f}s] [{name}] {msg}")
        payload = {"step": name, "status": msg, "elapsed_s": round(elapsed, 2), "done": False}
        if extra:
            payload.update(extra)
        push_sse(payload)

    def worker():
        try:
            research_blocks = []
            current_prompt = user_prompt

            emit_step("init", f"Starting your request ({len(prepared_images)} image(s))...")

            if prepared_images:
                emit_step("image_scan", "Analyzing your uploaded image...")
                clip_candidates = []
                try:
                    clip_candidates = _predict_foods_from_bytes(prepared_images, 5)
                except Exception as e:
                    print(f"❌ [CLIP ERR] {type(e).__name__}: {e}")
                    traceback.print_exc()
                    emit_step("image_error", f"Could not complete image check ({type(e).__name__}); continuing with text.")

                if clip_candidates:
                    names = [c["food_name"] for c in clip_candidates]
                    print(f"✅ [CLIP KEPT] {names}")
                    research_blocks.append({
                        "source": "clip_image_recognition",
                        "candidates": clip_candidates,
                        "original_prompt": current_prompt,
                    })
                    enriched = f"{current_prompt} [CLIP candidates: {', '.join(names)}]" if current_prompt else f"CLIP candidates: {', '.join(names)}"
                    emit_step(
                        "image_matches",
                        f"Found {len(clip_candidates)} possible matches: {', '.join(names)}.",
                        {"clip_options": clip_candidates, "suggested_prompt": enriched}
                    )
                    opts = "\n".join(
                        f"{i+1}. **{c['food_name']}**" + (f" ({c['confidence']})" if c.get("confidence") else "")
                        for i, c in enumerate(clip_candidates)
                    )
                    ask_text = f"Are these what you want?\n{opts}\n\nChoose one option or reply with the exact item."
                    try:
                        _persist_chat_record(auth_user, current_prompt or "[Image Upload]", ask_text, first_image_tuple)
                    except Exception as save_err:
                        print(f"❌ [CLIP HISTORY SAVE ERR] {save_err}")
                        traceback.print_exc()

                    print(f"🛑 [CLIP STOP] Asking user to confirm (+{time.perf_counter() - flow_start:.2f}s)")
                    push_sse({
                        "token": ask_text,
                        "done": True,
                        "clip_options": clip_candidates,
                        "suggested_prompt": enriched,
                        "images": [],
                    })
                    return

                print("⚠️ [CLIP EMPTY] No candidates returned")
                emit_step("image_none", "No clear food matches found in the image.")
                if not current_prompt:
                    fallback_msg = "Couldn't identify that image. Which food is it?"
                    try:
                        _persist_chat_record(auth_user, "[Image Upload]", fallback_msg, first_image_tuple)
                    except Exception as save_err:
                        print(f"❌ [IMAGE NONE SAVE ERR] {save_err}")
                    push_sse({"token": fallback_msg, "done": True, "images": []})
                    return

            if current_prompt:
                stop_words = {
                    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'am', 'i', 'me', 'my',
                    'want', 'to', 'how', 'what', 'which', 'who', 'why', 'when', 'where',
                    'for', 'of', 'in', 'on', 'with', 'or', 'vs', 'and', 'can', 'should',
                    'compare', 'comparison', 'prepare', 'make', 'making', 'recipe',
                    'cook', 'cooking', 'eat', 'eating', 'food', 'foods', 'dish',
                    'good', 'bad', 'best', 'tell', 'about', 'give', 'explain', 'show'
                }
                clean_words = [w for w in re.findall(r'\b\w+\b', current_prompt.lower()) if len(w) >= 2 and w not in stop_words]
                print(f"🔑 [KEYWORDS] {clean_words}")

                if clean_words:
                    emit_step("keywords", f"Looking for terms: {', '.join(clean_words[:8])}")

                    emit_step("health_lookup", "Checking health records...")
                    t_d_sql = time.perf_counter()
                    d_q = Q()
                    for t in clean_words:
                        d_q |= Q(name__icontains=t) | Q(type__icontains=t) | Q(info__icontains=t) | Q(symptoms__icontains=t) | Q(medicines__icontains=t) | Q(f2avoid__icontains=t)
                    d_cands = list(Disease.objects.filter(d_q).distinct()[:MAX_AI_CANDIDATES])
                    print(f"🗄️ [DISEASE SQL] {len(d_cands)} rows (cap={MAX_AI_CANDIDATES}) in {time.perf_counter() - t_d_sql:.2f}s -> {[d.name[:35] for d in d_cands]}")
                    emit_step("health_found", f"Found {len(d_cands)} health candidate(s) (top {MAX_AI_CANDIDATES} max).")

                    if d_cands:
                        emit_step("health_filter", f"Shortlisting top {len(d_cands)} health record(s)...")
                        t_d_ai = time.perf_counter()
                        d_objs = [{"name": d.name, "type": d.type, "info": d.info, "symptoms": d.symptoms, "medicines": d.medicines, "foods_to_avoid": d.f2avoid} for d in d_cands]
                        ai_d = ask_ai_to_filter_names(current_prompt, d_objs)
                        print(f"🤖 [DISEASE AI] {time.perf_counter() - t_d_ai:.2f}s -> {ai_d}")
                        ai_d_set = {str(x).strip().lower() for x in (ai_d or []) if str(x).strip()}
                        p_low = current_prompt.lower()
                        kept_d, kept_d_names = 0, []
                        for d in d_cands:
                            dn = str(d.name or "").strip().lower()
                            if (dn and any(n in dn or dn in n for n in ai_d_set)) or (dn and dn in p_low) or ("jaundice" in dn and "yellow" in clean_words and "eyes" in clean_words):
                                kept_d += 1
                                kept_d_names.append(d.name)
                                research_blocks.append({"source": "disease_database", "name": d.name, "type": d.type, "info": d.info, "symptoms": d.symptoms, "medicines": d.medicines, "foods_to_avoid": d.f2avoid})
                        print(f"➕ [DISEASE KEPT] {kept_d} -> {kept_d_names}")
                        emit_step(
                            "health_selected",
                            f"Selected {kept_d} health record(s)" + (f": {', '.join(kept_d_names[:4])}." if kept_d_names else ".")
                        )

                    emit_step("food_lookup", "Checking food records...")
                    t_f_sql = time.perf_counter()
                    f_q = Q()
                    for t in clean_words:
                        f_q |= Q(item__icontains=t) | Q(variant__icontains=t) | Q(type__icontains=t) | Q(info__icontains=t) | Q(nutrients__icontains=t) | Q(benefits__icontains=t) | Q(method__icontains=t)
                    f_cands = list(Food.objects.filter(f_q).distinct()[:MAX_AI_CANDIDATES])
                    print(f"🗄️ [FOOD SQL] {len(f_cands)} rows (cap={MAX_AI_CANDIDATES}) in {time.perf_counter() - t_f_sql:.2f}s -> {[f.variant or f.item for f in f_cands]}")
                    emit_step("food_found", f"Found {len(f_cands)} food candidate(s) (top {MAX_AI_CANDIDATES} max).")

                    if f_cands:
                        emit_step("food_filter", f"Shortlisting top {len(f_cands)} food item(s)...")
                        t_f_ai = time.perf_counter()
                        f_objs = [{"item": f.item, "variant": f.variant, "type": f.type, "info": f.info, "nutrients": f.nutrients, "benefits": f.benefits, "hazards": getattr(f, 'hazards', ''), "method": str(f.method or "")} for f in f_cands]
                        ai_f = ask_ai_to_filter_names(current_prompt, f_objs)
                        print(f"🤖 [FOOD AI] {time.perf_counter() - t_f_ai:.2f}s -> {ai_f}")
                        ai_f_set = {str(x).strip().lower() for x in (ai_f or []) if str(x).strip()}
                        p_low = current_prompt.lower()
                        kept_f, kept_f_labels = 0, []
                        for f in f_cands:
                            fv = (f.variant or "").strip().lower()
                            fi = (f.item or "").strip().lower()
                            label = f"{f.item} ({f.variant})" if f.variant else f.item
                            if (fv and (any(n in fv or fv in n for n in ai_f_set) or fv in p_low)) or (fi and (any(n in fi or fi in n for n in ai_f_set) or fi in p_low)):
                                kept_f += 1
                                kept_f_labels.append(label)
                                research_blocks.append({
                                    "source": "food_database", "item": f.item, "variant": f.variant, "type": f.type,
                                    "info": f.info, "nutrients": f.nutrients, "benefits": f.benefits,
                                    "hazards": getattr(f, 'hazards', ''), "image_url": f.image.url if f.image else "",
                                    "method": str(f.method or "")
                                })
                        print(f"➕ [FOOD KEPT] {kept_f} -> {kept_f_labels}")
                        emit_step(
                            "food_selected",
                            f"Selected {kept_f} food item(s)" + (f": {', '.join(kept_f_labels[:4])}." if kept_f_labels else ".")
                        )
                else:
                    print("⚠️ [KEYWORDS EMPTY] Only stop words found")
                    emit_step("keywords_empty", "Using your prompt directly.")

            if not research_blocks and not current_prompt:
                print("🛑 [ABORT] Empty prompt and empty research_blocks")
                push_sse({'token': 'No relevant data found.', 'done': True, 'images': []})
                return

            payload = {"user_prompt": current_prompt, "research_data": research_blocks}
            print(f"🚀 [ENGINE REQ] {CHAT_ENGINE_URL} | blocks={len(research_blocks)} | json_chars={len(json.dumps(payload))}")
            emit_step("preparing_answer", "Preparing context for response...")

            chunks, chars = 0, 0
            bot_parts = []
            t_eng = time.perf_counter()
            try:
                with httpx.Client(timeout=httpx.Timeout(60.0, read=1200.0, write=1200.0, pool=60.0)) as client:
                    with client.stream("POST", CHAT_ENGINE_URL, json=payload) as resp:
                        print(f"📥 [ENGINE OPEN] HTTP {resp.status_code} in {time.perf_counter() - t_eng:.2f}s")
                        resp.raise_for_status()
                        emit_step("streaming_answer", "Streaming your response...")
                        for raw_line in resp.iter_lines():
                            if raw_line and raw_line.strip().startswith("data:"):
                                payload_str = raw_line.strip()[5:].strip()
                                try:
                                    parsed = json.loads(payload_str)
                                    tok = parsed.get("token")
                                    if tok:
                                        bot_parts.append(str(tok))
                                        chars += len(str(tok))
                                except json.JSONDecodeError:
                                    pass
                                chunks += 1
                                event_queue.put_nowait(f"data: {payload_str}\n\n")

                full_bot_reply = "".join(bot_parts).strip()
                if full_bot_reply:
                    try:
                        _persist_chat_record(auth_user, current_prompt, full_bot_reply, first_image_tuple)
                        emit_step("history_saved", "Saved this reply to your chat history.")
                    except Exception as save_err:
                        print(f"❌ [HISTORY SAVE ERR] {type(save_err).__name__}: {save_err}")
                        traceback.print_exc()

                print(f"🏁 [DONE] chunks={chunks} | chars={chars} | total={time.perf_counter() - flow_start:.2f}s")
                print("=" * 70 + "\n")
            except Exception as e:
                print(f"❌ [ENGINE ERR] {type(e).__name__}: {e}")
                traceback.print_exc()
                print("=" * 70 + "\n")
                emit_step("response_error", f"Could not complete response ({type(e).__name__}).")
                push_sse({'token': f'Connection failed: {str(e)}', 'done': True, 'images': []})
        except Exception as outer_e:
            print(f"💥 [WORKER CRASH] {type(outer_e).__name__}: {outer_e}")
            traceback.print_exc()
            push_sse({'token': f'Stream error: {str(outer_e)}', 'done': True, 'images': []})
        finally:
            event_queue.put_nowait(SENTINEL)

    threading.Thread(target=worker, daemon=True).start()

    def sync_stream():
        while True:
            item = event_queue.get()
            if item is SENTINEL:
                break
            yield item

    return StreamingHttpResponse(sync_stream(), content_type="text/event-stream")

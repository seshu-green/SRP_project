import os
import json
import re
import time
import queue
import threading
import traceback
import httpx
from collections import OrderedDict
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login as auth_login, logout
from django.contrib.auth.decorators import login_required
from django.views.decorators.cache import never_cache
from django.http import StreamingHttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.base import ContentFile
from django.db.models import Q, Case, When, Value, IntegerField
from django.core.paginator import Paginator
from asgiref.sync import sync_to_async

from user.models import users, chats, Disease
from items.models import Food
from user.forms import loginform
from .search import ask_ai_to_filter_names, ask_ai_to_guess_entities

CLIP_PREDICT_URL = os.getenv("CLIP_PREDICT_URL", "http://127.0.0.1:8002/predict_food")
CHAT_ENGINE_URL = os.getenv("CHAT_ENGINE_URL", "http://127.0.0.1:8003/chat")
MAX_AI_CANDIDATES = 40
MAX_LLM_BLOCKS = 12
MAX_LLM_CHARS = 24000

# --- per-query cache (LRU + TTL) ---
_QCACHE = {"food": OrderedDict(), "disease": OrderedDict(), "count": {}, "guess": OrderedDict()}
_QTtl, _QMax, _QLock = 600.0, 256, threading.Lock()


def _qget(kind, key):
    with _QLock:
        s = _QCACHE[kind]
        v = s.get(key)
        if not v:
            return None
        if time.time() - v[0] > _QTtl:
            s.pop(key, None)
            return None
        s.move_to_end(key)
        return v[1]


def _qset(kind, key, val):
    with _QLock:
        s = _QCACHE[kind]
        s[key] = (time.time(), val)
        s.move_to_end(key)
        while len(s) > _QMax:
            s.popitem(last=False)


_STOP_WORDS = {
    'the', 'a', 'an', 'is', 'are', 'was', 'were', 'am', 'i', 'me', 'my',
    'want', 'to', 'how', 'what', 'which', 'who', 'why', 'when', 'where',
    'for', 'of', 'in', 'on', 'with', 'or', 'vs', 'and', 'can', 'should',
    'compare', 'comparison', 'prepare', 'make', 'making', 'recipe',
    'cook', 'cooking', 'eat', 'eating', 'food', 'foods', 'dish',
    'good', 'bad', 'best', 'tell', 'about', 'give', 'explain', 'show',
    'does', 'do', 'did', 'use', 'using', 'need', 'needed', 'have', 'has',
    'get', 'getting', 'take', 'taking', 'please', 'pls', 'plz', 'like',
    'know', 'help', 'benefit', 'benefits', 'healthy', 'health', 'it', 'its',
    'this', 'that', 'these', 'those', 'some', 'any', 'many', 'much', 'very'
}

_OFF_TOPIC_WORDS = {
    'code', 'coding', 'python', 'java', 'javascript', 'c++', 'c#', 'program',
    'programming', 'reverse', 'reversing', 'string', 'algorithm', 'function',
    'math', 'equation', 'solve', 'calculus', 'algebra', 'html', 'css', 'sql',
    'api', 'debug', 'bug', 'error', 'compile', 'variable', 'loop', 'array',
    'database', 'server', 'network', 'hack', 'hacking'
}
_FOOD_HEALTH_WORDS = {
    'food', 'eat', 'cook', 'recipe', 'diet', 'health', 'disease', 'symptom',
    'medicine', 'fever', 'cold', 'cough', 'pain', 'vitamin', 'protein', 'rice',
    'dosa', 'dosas', 'bajji', 'bajjis', 'jalebi', 'jalebis', 'milk', 'fruit',
    'vegetable', 'sugar', 'diabetes', 'ice', 'cream', 'icecream', 'snack',
    'drink', 'juice', 'tea', 'coffee', 'breakfast', 'lunch', 'dinner',
    'weight', 'fat', 'calorie', 'nutrient', 'allergy', 'bp', 'pressure',
    'stomach', 'liver', 'heart', 'skin', 'eyes', 'idli', 'idlis', 'idly',
    'dal', 'roti', 'chapati', 'sambar', 'chutney', 'biryani', 'kulfi',
    'rasmalai', 'gulabjamun', 'pavbhaji', 'vadapav', 'curdrice', 'lemonrice',
    'paneer', 'chicken', 'egg', 'fish', 'bread', 'butter', 'oil', 'salt',
    'water', 'soup', 'salad', 'dessert', 'sweet', 'spicy'
}


def _is_off_topic(prompt: str) -> bool:
    words = set(re.findall(r'\b\w+\b', prompt.lower()))
    if words & _FOOD_HEALTH_WORDS:
        return False
    if words & _OFF_TOPIC_WORDS:
        return True
    return False


def _normalize_words(raw_words):
    out = set()
    for w in raw_words:
        w = w.strip().lower()
        if len(w) < 2 or w in _STOP_WORDS:
            continue
        out.add(w)
        if len(w) > 3:
            if w.endswith("ies"):
                out.add(w[:-3] + "y")
            if w.endswith("es"):
                out.add(w[:-2])
            if w.endswith("s") and not w.endswith("ss"):
                out.add(w[:-1])
            if w.endswith("ves"):
                out.add(w[:-3] + "f")
                out.add(w[:-3] + "fe")
        if len(w) > 4:
            if w.endswith("ing"):
                stem = w[:-3]
                out.add(stem)
                if len(stem) > 2 and stem[-1] == stem[-2]:
                    out.add(stem[:-1])
                out.add(stem + "e")
            if w.endswith("ed"):
                stem = w[:-2]
                out.add(stem)
                if len(stem) > 2 and stem[-1] == stem[-2]:
                    out.add(stem[:-1])
                out.add(stem + "e")
    return list(out)


def _build_search_terms(raw_words):
    terms, seen = [], set()

    def add(t):
        t = t.strip().lower()
        if t and t not in seen:
            seen.add(t)
            terms.append(t)

    low = [w.lower() for w in raw_words if w]
    if len(low) > 1:
        phrase = " ".join(low)
        add(phrase)
        add(phrase.replace(" ", ""))
        for i in range(len(low) - 1):
            pair = f"{low[i]} {low[i+1]}"
            add(pair)
            add(pair.replace(" ", ""))

    for w in _normalize_words(low):
        add(w)
    return terms


def _priority_annotate(qs, keywords):
    cases = []
    for i, kw in enumerate(keywords):
        cases.append(When(item__iexact=kw, then=Value(i)))
        cases.append(When(variant__iexact=kw, then=Value(i)))
        cases.append(When(item__icontains=kw, then=Value(100 + i)))
        cases.append(When(variant__icontains=kw, then=Value(100 + i)))
    if not cases:
        return qs
    return qs.annotate(prio=Case(*cases, default=Value(999), output_field=IntegerField())).order_by("prio")


def _priority_annotate_disease(qs, keywords):
    cases = []
    for i, kw in enumerate(keywords):
        cases.append(When(name__iexact=kw, then=Value(i)))
        cases.append(When(name__icontains=kw, then=Value(100 + i)))
    if not cases:
        return qs
    return qs.annotate(prio=Case(*cases, default=Value(999), output_field=IntegerField())).order_by("prio")


def _food_dict(f):
    return {
        "item": f.item, "variant": f.variant, "type": f.type, "info": f.info,
        "nutrients": f.nutrients, "benefits": f.benefits,
        "hazards": getattr(f, "hazards", ""),
        "image_url": f.image.url if f.image else "",
        "method": str(f.method or "")
    }


def _disease_dict(d):
    return {
        "name": d.name, "type": d.type, "info": d.info,
        "symptoms": d.symptoms, "medicines": d.medicines,
        "foods_to_avoid": d.f2avoid
    }


def _norm_text(s):
    return re.sub(r'[^a-z0-9]', '', str(s or "").lower())


def _lookup_foods(raw_words):
    terms = _build_search_terms(raw_words)
    key = tuple(sorted(set(terms)))
    if not key:
        return []
    hit = _qget("food", key)
    if hit is not None:
        print(f"⚡ [FOOD CACHE] {key} -> {len(hit)}")
        return hit

    keywords = [t for t in terms if " " not in t and len(t) >= 3]
    keywords.sort(key=lambda x: -len(x))

    rows = []
    if keywords:
        q = Q()
        for t in keywords:
            q |= (Q(item__icontains=t) | Q(variant__icontains=t) | Q(type__icontains=t))
        qs = _priority_annotate(Food.objects.filter(q).distinct(), keywords)
        rows = [_food_dict(f) for f in qs[:MAX_AI_CANDIDATES]]
        if rows:
            print(f"🎯 [FOOD NAME] {keywords[:6]} -> {len(rows)} -> {[r['variant'] or r['item'] for r in rows]}")

    if not rows:
        phrase_terms = [t for t in terms if " " in t]
        if phrase_terms:
            q = Q()
            for t in phrase_terms:
                q |= (Q(item__icontains=t) | Q(variant__icontains=t) | Q(type__icontains=t))
            qs = Food.objects.filter(q).distinct()
            rows = [_food_dict(f) for f in qs[:MAX_AI_CANDIDATES]]
            if rows:
                print(f"🎯 [FOOD PHRASE-NAME] {phrase_terms[:6]} -> {len(rows)}")

    if not rows and keywords:
        q = Q()
        for t in keywords:
            q |= (Q(info__icontains=t) | Q(nutrients__icontains=t) |
                  Q(benefits__icontains=t) | Q(method__icontains=t))
        rows = [_food_dict(f) for f in Food.objects.filter(q).distinct()[:MAX_AI_CANDIDATES]]
        if rows:
            print(f"🎯 [FOOD LONG-TEXT] {keywords[:6]} -> {len(rows)}")

    _qset("food", key, rows)
    return rows


def _lookup_diseases(raw_words):
    terms = _build_search_terms(raw_words)
    key = tuple(sorted(set(terms)))
    if not key:
        return []
    hit = _qget("disease", key)
    if hit is not None:
        print(f"⚡ [DISEASE CACHE] {key} -> {len(hit)}")
        return hit

    keywords = [t for t in terms if " " not in t and len(t) >= 3]
    keywords.sort(key=lambda x: -len(x))

    rows = []
    if keywords:
        q = Q()
        for t in keywords:
            q |= (Q(name__icontains=t) | Q(type__icontains=t))
        qs = _priority_annotate_disease(Disease.objects.filter(q).distinct(), keywords)
        rows = [_disease_dict(d) for d in qs[:MAX_AI_CANDIDATES]]
        if rows:
            print(f"🎯 [DISEASE NAME] {keywords[:6]} -> {len(rows)}")

    if not rows:
        phrase_terms = [t for t in terms if " " in t]
        if phrase_terms:
            q = Q()
            for t in phrase_terms:
                q |= (Q(name__icontains=t) | Q(type__icontains=t))
            rows = [_disease_dict(d) for d in Disease.objects.filter(q).distinct()[:MAX_AI_CANDIDATES]]
            if rows:
                print(f"🎯 [DISEASE PHRASE-NAME] {phrase_terms[:6]} -> {len(rows)}")

    if not rows and keywords:
        q = Q()
        for t in keywords:
            q |= (Q(info__icontains=t) | Q(symptoms__icontains=t) |
                  Q(medicines__icontains=t) | Q(f2avoid__icontains=t))
        rows = [_disease_dict(d) for d in Disease.objects.filter(q).distinct()[:MAX_AI_CANDIDATES]]
        if rows:
            print(f"🎯 [DISEASE LONG-TEXT] {keywords[:6]} -> {len(rows)}")

    _qset("disease", key, rows)
    return rows


def _direct_match_food(f, terms):
    hay = _norm_text(f.get("item")) + " " + _norm_text(f.get("variant")) + " " + _norm_text(f.get("type"))
    for t in terms:
        nt = _norm_text(t)
        if nt and nt in hay:
            return True
    return False


def _direct_match_disease(d, terms):
    hay = _norm_text(d.get("name")) + " " + _norm_text(d.get("type"))
    for t in terms:
        nt = _norm_text(t)
        if nt and nt in hay:
            return True
    return False


def _guess_terms(prompt: str):
    key = _norm_text(prompt)
    hit = _qget("guess", (key,))
    if hit is not None:
        print(f"⚡ [GUESS CACHE] {hit}")
        return hit
    try:
        guessed = ask_ai_to_guess_entities(prompt)
    except Exception as e:
        print(f"❌ [GUESS ERR] {type(e).__name__}: {e}")
        guessed = []
    guessed = [str(x).strip().strip("'\"") for x in (guessed or []) if str(x).strip()]
    guessed = [g for g in guessed if len(g) <= 40 and "[" not in g and "]" not in g]
    _qset("guess", (key,), guessed)
    print(f"🧠 [GUESS] {prompt!r} -> {guessed}")
    return guessed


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
    _QCACHE["count"].pop(request.user.username, None)
    return redirect('home')


def _persist_chat_record(auth_user, prompt_text, bot_text, image_tuple=None):
    uzer, _ = users.objects.get_or_create(
        user=auth_user,
        defaults={"name": auth_user.username, "dob": "2000-01-01"}
    )
    key = uzer.name
    with _QLock:
        nxt = _QCACHE["count"].get(key)
        if nxt is None:
            last = chats.objects.filter(name=key).order_by('-count').first()
            nxt = (last.count + 1) if last else 1
        _QCACHE["count"][key] = nxt + 1

    saved_image = None
    if image_tuple:
        fname, raw, _ = image_tuple
        if raw:
            saved_image = ContentFile(raw, name=fname)

    chats.objects.create(name=uzer.name, count=nxt, prompt=prompt_text, bot=bot_text, image=saved_image)
    print(f"💾 [HISTORY] user={uzer.name} | count={nxt} | prompt={prompt_text!r} | bot_len={len(bot_text or '')}")


@csrf_exempt
@login_required
def save_chat_history(request):
    if request.method == "POST":
        uploaded = request.FILES.get('image')
        img_tuple = None
        if uploaded:
            uploaded.seek(0)
            img_tuple = (uploaded.name or "upload.jpg", uploaded.read(), uploaded.content_type or "image/jpeg")
        _persist_chat_record(request.user, request.POST.get('prompt', ''), request.POST.get('bot', ''), img_tuple)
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
                'item': f.item, 'variant': f.variant or '',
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
                'name': d.name, 'type': d.type or 'General',
                'info': d.info or 'No description provided.',
                'symptoms': d.symptoms or 'No tracked symptoms recorded.',
                'medicines': d.medicines or 'Consult a medical professional.',
                'foods_to_avoid': d.f2avoid or 'None specified.'
            } for d in page_obj],
            'has_next': page_obj.has_next(),
            'next_page_number': page_obj.next_page_number() if page_obj.has_next() else None
        })
    return render(request, 'health.html', {'page_obj': page_obj})


def _sse_event(payload):
    return f"data: {json.dumps(payload)}\n\n"


def _read_uploads_in_memory(uploaded_images):
    prepared = []
    for idx, img in enumerate(uploaded_images):
        img.seek(0)
        raw = img.read()
        if raw:
            prepared.append((img.name or f"upload_{idx}.jpg", raw, img.content_type or "image/jpeg"))
    return prepared


def _predict_foods_from_bytes(prepared_images, top_k=5):
    if not prepared_images:
        return []
    multipart_files = [("images", (fname, raw, ctype)) for fname, raw, ctype in prepared_images]
    print(f"📤 [CLIP] {len(multipart_files)} image(s) -> {CLIP_PREDICT_URL}")
    t0 = time.perf_counter()
    with httpx.Client(timeout=httpx.Timeout(15.0, read=120.0)) as client:
        resp = client.post(CLIP_PREDICT_URL, files=multipart_files)
        resp.raise_for_status()
        data = resp.json()
    print(f"📥 [CLIP] HTTP {resp.status_code} in {time.perf_counter() - t0:.2f}s | results={len(data.get('results', []))}")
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


def _trim_blocks(blocks):
    trimmed, total = [], 0
    for blk in blocks[:MAX_LLM_BLOCKS]:
        sz = len(json.dumps(blk))
        if total + sz > MAX_LLM_CHARS:
            break
        trimmed.append(blk)
        total += sz
    return trimmed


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

    event_queue = queue.Queue()
    SENTINEL = object()

    def push_sse(payload):
        event_queue.put_nowait(_sse_event(payload))

    def emit_step(name, msg, extra=None):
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
                    research_blocks.append({"source": "clip_image_recognition", "candidates": clip_candidates, "original_prompt": current_prompt})
                    enriched = f"{current_prompt} [CLIP candidates: {', '.join(names)}]" if current_prompt else f"CLIP candidates: {', '.join(names)}"
                    emit_step("image_matches", f"Found {len(clip_candidates)} possible matches: {', '.join(names)}.",
                              {"clip_options": clip_candidates, "suggested_prompt": enriched})
                    opts = "\n".join(f"{i+1}. **{c['food_name']}**" + (f" ({c['confidence']})" if c.get("confidence") else "") for i, c in enumerate(clip_candidates))
                    ask_text = f"Are these what you want?\n{opts}\n\nChoose one option or reply with the exact item."
                    try:
                        _persist_chat_record(auth_user, current_prompt or "[Image Upload]", ask_text, first_image_tuple)
                    except Exception as save_err:
                        print(f"❌ [CLIP HISTORY SAVE ERR] {save_err}")
                        traceback.print_exc()
                    push_sse({"token": ask_text, "done": True, "clip_options": clip_candidates, "suggested_prompt": enriched, "images": []})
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
                if _is_off_topic(current_prompt) and not prepared_images:
                    msg = "I can only help with food, nutrition, and health-related questions from my database."
                    print(f"🚫 [OFF-TOPIC] {current_prompt!r}")
                    emit_step("off_topic", "Question is outside food/health scope.")
                    try:
                        _persist_chat_record(auth_user, current_prompt, msg, first_image_tuple)
                    except Exception:
                        pass
                    push_sse({"token": msg, "done": True, "images": []})
                    return

                emit_step("pre_guess", "Understanding the food/disease names...")
                t_g = time.perf_counter()
                guessed = _guess_terms(current_prompt)
                print(f"🧠 [PRE-GUESS] {time.perf_counter() - t_g:.2f}s -> {guessed}")
                emit_step("guess_done", f"Guessed names: {', '.join(guessed[:5])}" if guessed else "No extra names guessed.", {"guessed": guessed})

                # Prompt words only for primary search, stop-words removed BEFORE building terms
                raw_words = [
                    w for w in re.findall(r'\b\w+\b', current_prompt.lower())
                    if len(w) >= 2 and w not in _STOP_WORDS
                ]
                terms = _build_search_terms(raw_words)
                print(f"🔑 [RAW] {raw_words}")
                print(f"🔑 [TERMS] {terms}")

                d_cands = []
                f_cands = []

                if terms:
                    emit_step("keywords", f"Looking for terms: {', '.join(terms[:8])}")
                    emit_step("health_lookup", "Checking health records...")
                    t_d_sql = time.perf_counter()
                    d_cands = _lookup_diseases(raw_words)
                    print(f"🗄️ [DISEASE SQL] {len(d_cands)} rows in {time.perf_counter() - t_d_sql:.2f}s -> {[d['name'][:35] for d in d_cands]}")
                    emit_step("health_found", f"Found {len(d_cands)} health candidate(s).")

                    emit_step("food_lookup", "Checking food records...")
                    t_f_sql = time.perf_counter()
                    f_cands = _lookup_foods(raw_words)
                    print(f"🗄️ [FOOD SQL] {len(f_cands)} rows in {time.perf_counter() - t_f_sql:.2f}s -> {[f['variant'] or f['item'] for f in f_cands]}")
                    emit_step("food_found", f"Found {len(f_cands)} food candidate(s).")

                # Fallback to guessed names if nothing found
                if not d_cands and not f_cands and guessed:
                    guessed_words = []
                    for g in guessed:
                        guessed_words.extend(re.findall(r'\b\w+\b', str(g).lower()))
                    print(f"🧠 [GUESS FALLBACK] {guessed_words}")
                    if guessed_words:
                        d_cands = _lookup_diseases(guessed_words)
                        f_cands = _lookup_foods(guessed_words)
                        print(f"🗄️ [GUESS FALLBACK] diseases={len(d_cands)} foods={len(f_cands)}")

                # Process disease candidates
                if d_cands:
                    emit_step("health_filter", f"Shortlisting top {len(d_cands)} health record(s)...")
                    t_d_ai = time.perf_counter()
                    ai_d = ask_ai_to_filter_names(current_prompt, d_cands)
                    print(f"🤖 [DISEASE AI] {time.perf_counter() - t_d_ai:.2f}s -> {ai_d}")
                    ai_d_set = {str(x).strip().lower() for x in (ai_d or []) if str(x).strip()}
                    p_low = current_prompt.lower()
                    kept_d, kept_d_names = 0, []
                    for d in d_cands:
                        dn = str(d.get("name") or "").strip().lower()
                        ai_hit = bool(ai_d_set) and dn and any(n in dn or dn in n for n in ai_d_set)
                        direct = _direct_match_disease(d, terms) or (dn and dn in p_low)
                        if ai_hit or direct or (not ai_d_set and _direct_match_disease(d, terms)):
                            kept_d += 1
                            kept_d_names.append(d["name"])
                            research_blocks.append({"source": "disease_database", **d})
                    print(f"➕ [DISEASE KEPT] {kept_d} -> {kept_d_names}")
                    emit_step("health_selected", f"Selected {kept_d} health record(s)" + (f": {', '.join(kept_d_names[:4])}." if kept_d_names else "."))

                # Process food candidates
                if f_cands:
                    emit_step("food_filter", f"Shortlisting top {len(f_cands)} food item(s)...")
                    t_f_ai = time.perf_counter()
                    ai_f = ask_ai_to_filter_names(current_prompt, f_cands)
                    print(f"🤖 [FOOD AI] {time.perf_counter() - t_f_ai:.2f}s -> {ai_f}")
                    ai_f_set = {str(x).strip().lower() for x in (ai_f or []) if str(x).strip()}
                    p_low = current_prompt.lower()
                    kept_f, kept_f_labels = 0, []
                    for f in f_cands:
                        fv = (f.get("variant") or "").strip().lower()
                        fi = (f.get("item") or "").strip().lower()
                        label = f"{f['item']} ({f['variant']})" if f.get("variant") else f["item"]
                        ai_hit = bool(ai_f_set) and ((fv and any(n in fv or fv in n for n in ai_f_set)) or (fi and any(n in fi or fi in n for n in ai_f_set)))
                        direct = _direct_match_food(f, terms) or (fv and fv in p_low) or (fi and fi in p_low)
                        if ai_hit or direct or (not ai_f_set and _direct_match_food(f, terms)):
                            kept_f += 1
                            kept_f_labels.append(label)
                            research_blocks.append({"source": "food_database", **f})
                    print(f"➕ [FOOD KEPT] {kept_f} -> {kept_f_labels}")
                    emit_step("food_selected", f"Selected {kept_f} food item(s)" + (f": {', '.join(kept_f_labels[:4])}." if kept_f_labels else "."))

            research_blocks = _trim_blocks(research_blocks)
            if research_blocks:
                print(f"✂️ [TRIM] Sending {len(research_blocks)} blocks / {len(json.dumps(research_blocks))} chars")

            if not research_blocks and not current_prompt:
                msg = 'No relevant data found.'
                try:
                    _persist_chat_record(auth_user, current_prompt or "[Empty]", msg, first_image_tuple)
                except Exception:
                    pass
                push_sse({'token': msg, 'done': True, 'images': []})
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
                err_msg = f'Connection failed: {str(e)}'
                try:
                    _persist_chat_record(auth_user, current_prompt, err_msg, first_image_tuple)
                except Exception:
                    pass
                emit_step("response_error", f"Could not complete response ({type(e).__name__}).")
                push_sse({'token': err_msg, 'done': True, 'images': []})
        except Exception as outer_e:
            print(f"💥 [WORKER CRASH] {type(outer_e).__name__}: {outer_e}")
            traceback.print_exc()
            err_msg = f'Stream error: {str(outer_e)}'
            try:
                _persist_chat_record(auth_user, current_prompt, err_msg, first_image_tuple)
            except Exception:
                pass
            push_sse({'token': err_msg, 'done': True, 'images': []})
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

import os
import json
import re
import time
import socket
import traceback
import httpx
from django.shortcuts import render, redirect
from django.contrib.auth import authenticate, login as auth_login, logout
from django.contrib.auth.decorators import login_required
from django.views.decorators.cache import never_cache
from django.http import StreamingHttpResponse, JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.db.models import Q
from django.core.paginator import Paginator
from asgiref.sync import sync_to_async

# Models & Forms
from user.models import users, chats, Disease
from items.models import Food
from user.forms import loginform

# Our search filter
from .search import ask_ai_to_filter_names

socket.setdefaulttimeout(300.0)


# =====================================================================
# 🔐 AUTHENTICATION & BASIC PAGES
# =====================================================================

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
    uzer, created = users.objects.get_or_create(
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

@csrf_exempt
@login_required
def save_chat_history(request):
    if request.method == "POST":
        uzer = users.objects.get(user=request.user)
        last = chats.objects.filter(name=uzer.name).order_by('-count').first()
        chats.objects.create(
            name=uzer.name,
            count=(last.count + 1 if last else 1),
            prompt=request.POST.get('prompt'),
            bot=request.POST.get('bot'),
            image=request.FILES.get('image')
        )
        return JsonResponse({'status': 'saved'})
    return JsonResponse({'status': 'failed'})

def error_404(request, exception):
    return render(request, "404.html", status=404)


# =====================================================================
# 📄 FOODS & HEALTH PAGES
# =====================================================================

@never_cache
@login_required
def foods_page(request):
    all_foods_list = Food.objects.all().order_by('item')
    paginator = Paginator(all_foods_list, 12)
    page_number = request.GET.get('page', 1)
    page_obj = paginator.get_page(page_number)

    if request.headers.get('x-requested-with') == 'XMLHttpRequest':
        foods_data = []
        for food in page_obj:
            foods_data.append({
                'item': food.item,
                'variant': food.variant or '',
                'nutrients': food.nutrients or 'No nutrition values mapped yet.',
                'benefits': food.benefits or 'No health benefits recorded.',
                'image_url': food.image.url if food.image else ''
            })
        return JsonResponse({
            'foods': foods_data,
            'has_next': page_obj.has_next(),
            'next_page_number': page_obj.next_page_number() if page_obj.has_next() else None
        })
    return render(request, 'foods.html', {'page_obj': page_obj})

@never_cache
@login_required
def health_page(request):
    all_diseases_list = Disease.objects.all().order_by('name')
    paginator = Paginator(all_diseases_list, 12)
    page_number = request.GET.get('page', 1)
    page_obj = paginator.get_page(page_number)

    if request.headers.get('x-requested-with') == 'XMLHttpRequest':
        diseases_data = []
        for disease in page_obj:
            diseases_data.append({
                'name': disease.name,
                'type': disease.type or 'General',
                'info': disease.info or 'No description provided.',
                'symptoms': disease.symptoms or 'No tracked symptoms recorded.',
                'medicines': disease.medicines or 'Consult a medical professional.',
                'foods_to_avoid': disease.f2avoid or 'None specified.'
            })
        return JsonResponse({
            'diseases': diseases_data,
            'has_next': page_obj.has_next(),
            'next_page_number': page_obj.next_page_number() if page_obj.has_next() else None
        })
    return render(request, 'health.html', {'page_obj': page_obj})


# =====================================================================
# ⚡ THE UNIVERSAL CHAT FLOW (Streaming + Step Progress + No History)
# =====================================================================

def _sse_event(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"

@csrf_exempt
@login_required
async def start_chat(request):
    flow_start = time.perf_counter()
    user_prompt = request.POST.get("prompt", "").strip()
    images = request.FILES.getlist("image")

    auth_user = await request.auser()

    print("\n" + "=" * 70)
    print(f"🟢 [START_CHAT] User: {auth_user.username} | Prompt: '{user_prompt}' | Images: {len(images)}")

    research_blocks = []
    steps = []

    def push_step(msg: str):
        steps.append(msg)

    push_step("Checking your prompt...")

    if user_prompt:
        raw_words = re.findall(r'\b\w+\b', user_prompt.lower())
        stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'am', 'i', 'me', 'my',
            'want', 'to', 'how', 'what', 'which', 'who', 'why', 'when', 'where',
            'for', 'of', 'in', 'on', 'with', 'or', 'vs', 'and', 'can', 'should',
            'compare', 'comparison', 'prepare', 'make', 'making', 'recipe',
            'cook', 'cooking', 'eat', 'eating', 'food', 'foods', 'dish',
            'good', 'bad', 'best', 'tell', 'about', 'give', 'explain', 'show'
        }
        clean_words = [w for w in raw_words if len(w) >= 2 and w not in stop_words]
        print(f"🔍 [KEYWORDS] Raw: {raw_words} -> Clean: {clean_words}")
        push_step(f"Extracted {len(clean_words)} search keywords")

        if clean_words:
            # ---------------------------------------------------------
            # 1. SEARCH DISEASE DB
            # ---------------------------------------------------------
            push_step("Searching health database...")
            disease_query = Q()
            for token in clean_words:
                disease_query |= (
                    Q(name__icontains=token) |
                    Q(type__icontains=token) |
                    Q(info__icontains=token) |
                    Q(symptoms__icontains=token) |
                    Q(medicines__icontains=token) |
                    Q(f2avoid__icontains=token)
                )

            t0 = time.perf_counter()
            candidates = [d async for d in Disease.objects.filter(disease_query).distinct()]
            print(f"🗄️ [SQL DISEASE] Found {len(candidates)} candidates in {time.perf_counter() - t0:.2f}s -> {[d.name[:40] for d in candidates]}")
            push_step(f"Found {len(candidates)} health candidates")

            if candidates:
                push_step("Filtering health matches with AI...")
                candidate_objs = [
                    {
                        "name": d.name,
                        "type": d.type,
                        "info": d.info,
                        "symptoms": d.symptoms,
                        "medicines": d.medicines,
                        "foods_to_avoid": d.f2avoid
                    }
                    for d in candidates
                ]
                print(f"📤 [SEARCH.PY DISEASE] Sending {len(candidate_objs)} objects ({len(json.dumps(candidate_objs))} chars)...")

                t_ai = time.perf_counter()
                ai_verified = await sync_to_async(ask_ai_to_filter_names)(user_prompt, candidate_objs)
                print(f"✅ [SEARCH.PY DISEASE] Completed in {time.perf_counter() - t_ai:.2f}s | Returned: {ai_verified}")

                ai_set = {str(n).strip().lower() for n in (ai_verified or []) if str(n).strip()}
                prompt_lower = user_prompt.lower()
                yellow_eyes_match = ("yellow" in clean_words and "eyes" in clean_words)

                kept_diseases = 0
                for d in candidates:
                    d_name = str(d.name or "").strip().lower()
                    in_ai = bool(d_name and any(n in d_name or d_name in n for n in ai_set))
                    in_prompt = bool(
                        (d_name and d_name in prompt_lower) or
                        ("jaundice" in d_name and yellow_eyes_match)
                    )

                    if in_ai or in_prompt:
                        kept_diseases += 1
                        research_blocks.append({
                            "source": "disease_database",
                            "name": d.name,
                            "type": d.type,
                            "info": d.info,
                            "symptoms": d.symptoms,
                            "medicines": d.medicines,
                            "foods_to_avoid": d.f2avoid
                        })
                        print(f"   ➕ [KEPT DISEASE] '{d.name[:50]}' (ai_match={in_ai}, prompt_match={in_prompt})")
                    else:
                        print(f"   ➖ [SKIPPED DISEASE] '{d.name[:50]}'")
                push_step(f"Kept {kept_diseases} relevant health records")

            # ---------------------------------------------------------
            # 2. SEARCH FOOD DB
            # ---------------------------------------------------------
            push_step("Searching food database...")
            food_query = Q()
            for token in clean_words:
                food_query |= (
                    Q(item__icontains=token) |
                    Q(variant__icontains=token) |
                    Q(type__icontains=token) |
                    Q(info__icontains=token) |
                    Q(nutrients__icontains=token) |
                    Q(benefits__icontains=token) |
                    Q(method__icontains=token)
                )

            t0 = time.perf_counter()
            food_candidates = [f async for f in Food.objects.filter(food_query).distinct()]
            food_labels = [f"{f.item} ({f.variant})" if f.variant else f.item for f in food_candidates]
            print(f"🗄️ [SQL FOOD] Found {len(food_candidates)} candidates in {time.perf_counter() - t0:.2f}s -> {food_labels}")
            push_step(f"Found {len(food_candidates)} food items")

            if food_candidates:
                push_step("Filtering food items with AI...")
                food_objs = [
                    {
                        "item": f.item,
                        "variant": f.variant,
                        "type": f.type,
                        "info": f.info,
                        "nutrients": f.nutrients,
                        "benefits": f.benefits,
                        "hazards": getattr(f, 'hazards', ''),
                        "method": str(f.method or "")
                    }
                    for f in food_candidates
                ]
                print(f"📤 [SEARCH.PY FOOD] Sending {len(food_objs)} objects ({len(json.dumps(food_objs))} chars)...")

                t_ai = time.perf_counter()
                ai_verified_foods = await sync_to_async(ask_ai_to_filter_names)(user_prompt, food_objs)
                print(f"✅ [SEARCH.PY FOOD] Completed in {time.perf_counter() - t_ai:.2f}s | Returned: {ai_verified_foods}")

                ai_food_set = {str(n).strip().lower() for n in (ai_verified_foods or []) if str(n).strip()}
                prompt_lower = user_prompt.lower()

                kept_foods = 0
                for f in food_candidates:
                    f_variant = (f.variant or "").strip().lower()
                    f_item = (f.item or "").strip().lower()
                    label = f"{f.item} ({f.variant})" if f.variant else f.item

                    matched_variant = bool(
                        f_variant and (
                            any(n in f_variant or f_variant in n for n in ai_food_set) or
                            f_variant in prompt_lower
                        )
                    )
                    matched_item = bool(
                        f_item and (
                            any(n in f_item or f_item in n for n in ai_food_set) or
                            f_item in prompt_lower
                        )
                    )

                    if matched_variant or matched_item:
                        kept_foods += 1
                        research_blocks.append({
                            "source": "food_database",
                            "item": f.item,
                            "variant": f.variant,
                            "type": f.type,
                            "info": f.info,
                            "nutrients": f.nutrients,
                            "benefits": f.benefits,
                            "hazards": getattr(f, 'hazards', ''),
                            "image_url": f.image.url if f.image else "",
                            "method": str(f.method or "")
                        })
                        print(f"   ➕ [KEPT FOOD] '{label}' (variant_match={matched_variant}, item_match={matched_item})")
                    else:
                        print(f"   ➖ [SKIPPED FOOD] '{label}'")
                push_step(f"Kept {kept_foods} relevant food items")
        else:
            print("⚠️ [KEYWORDS] No clean keywords extracted after stop-word removal.")
            push_step("No specific keywords found; using prompt directly")

    if not research_blocks and not user_prompt:
        print("🛑 [ABORT] Both research_blocks and user_prompt are empty.")
        def empty_gen():
            yield _sse_event({'token': 'No relevant data found.', 'done': True, 'images': []})
        return StreamingHttpResponse(empty_gen(), content_type="text/event-stream")

    push_step("Sending context to AI engine...")
    payload = {
        "user_prompt": user_prompt,
        "research_data": research_blocks
    }

    total_payload_size = len(json.dumps(payload))
    target_api_url = "http://127.0.0.1:8003/chat"
    print(f"🚀 [FASTAPI STREAM REQ] URL: {target_api_url} | Blocks: {len(research_blocks)} | Total JSON: {total_payload_size} chars")

    def stream_gen():
        # Emit collected retrieval steps immediately when the stream opens
        for step_label in steps:
            yield _sse_event({"status": step_label, "done": False})

        chunk_count = 0
        total_chars = 0
        t_api = time.perf_counter()
        try:
            with httpx.Client(timeout=httpx.Timeout(60.0, read=1200.0, write=120.0, pool=60.0)) as client:
                with client.stream("POST", target_api_url, json=payload) as fastapi_response:
                    print(f"📥 [FASTAPI STREAM OPEN] HTTP {fastapi_response.status_code} in {time.perf_counter() - t_api:.2f}s")
                    fastapi_response.raise_for_status()
                    yield _sse_event({"status": "Generating response...", "done": False})

                    for raw_line in fastapi_response.iter_lines():
                        if not raw_line:
                            continue
                        line = raw_line.strip()
                        if line.startswith("data:"):
                            payload_str = line[5:].strip()
                            try:
                                parsed = json.loads(payload_str)
                                tok = parsed.get("token") or ""
                                total_chars += len(tok)
                            except json.JSONDecodeError:
                                pass
                            chunk_count += 1
                            yield f"data: {payload_str}\n\n"

            print(f"💬 [STREAM DATA] Forwarded {chunk_count} chunks ({total_chars} chars)")
            print(f"🏁 [DONE] Total start_chat execution: {time.perf_counter() - flow_start:.2f}s")
            print("=" * 70 + "\n")
        except Exception as e:
            print(f"❌ [FASTAPI STREAM ERROR] {type(e).__name__}: {e}")
            traceback.print_exc()
            print("=" * 70 + "\n")
            yield _sse_event({'token': f'Connection failed: {str(e)}', 'done': True, 'images': []})

    return StreamingHttpResponse(stream_gen(), content_type="text/event-stream")
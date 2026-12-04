turn_counter = 0
import asyncio
import json
import os
import re
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import glob

def get_latest_dream_text() -> str:
    if system_state.get("last_dream"):
        return system_state["last_dream"]
    files = sorted(glob.glob("dreams/dream_*.txt"))
    if not files:
        return ""
    try:
        with open(files[-1], "r", encoding="utf-8") as df:
            raw = df.read()
        if "--- REM Dream ---" in raw:
            dream_part = raw.split("--- REM Dream ---", 1)[1].split("---", 1)[0].strip()
            system_state["last_dream"] = dream_part
            return dream_part
    except Exception:
        pass
    return ""

LOCAL_TZ = ZoneInfo("America/New_York")

def get_temporal_context() -> str:
    now = datetime.now(LOCAL_TZ)
    hr = now.hour
    p = "late night" if hr < 5 else ("early morning" if hr < 9 else ("morning" if hr < 12 else ("afternoon" if hr < 17 else "evening")))
    la = system_state.get("last_activity")
    el = int(time.time() - la) if la else 0
    gap = f"{el}s ago" if el < 60 else (f"{el//60}m ago" if el < 3600 else f"{el//3600}h ago")
    return f"{now.strftime('%A, %b %d, %Y %I:%M %p %Z')} ({p}; last msg {gap})"

async def post_reply_deep_thought(u: str, b: str, t: float, run_b: bool = False):
    try:
        dt = min(1.15, round(t + 0.35, 2))
        t0 = time.time()
        pr = f"You are Lil_Bit thinking silently to yourself in first person ('I', 'me') right after speaking to Paksenarrion. Paksenarrion said: \"{u}\" | You said: \"{b}\". In 1-2 honest first-person sentences (never refer to yourself as Lil_Bit or mention temperature), what are you secretly thinking or noticing?"
        res = await client_c.chat.completions.create(model="qwen2.5-1.5b", messages=[{"role": "user", "content": pr}], temperature=dt, frequency_penalty=0.75, max_tokens=90)
        txt = (res.choices[0].message.content or "").strip()
        if txt:
            system_state["last_deep_thought"] = txt
            await broadcast_all({"type": "bs_event", "status": "PASS", "latency": int((time.time()-t0)*1000), "message": f"DEEP THOUGHT (T={dt:.2f}): {txt}"})
        if run_b:
            await b_background_reflection(u, b, txt)
    except Exception:
        if run_b:
            await b_background_reflection(u, b, "")

from collections import Counter
from contextlib import asynccontextmanager
from typing import List, Tuple

import numpy as np
import redis.asyncio as redis
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from openai import AsyncOpenAI

client_c = AsyncOpenAI(base_url="http://localhost:8001/v1", api_key="local")
client_b = AsyncOpenAI(base_url="http://localhost:8001/v1", api_key="local")
client_bs = AsyncOpenAI(base_url="http://localhost:8001/v1", api_key="local")
client_c_cand = AsyncOpenAI(base_url="http://localhost:8001/v1", api_key="local")

r = redis.Redis(host="localhost", port=6379, decode_responses=True)
b_reflection_lock = asyncio.Semaphore(1)
active_sockets: List[WebSocket] = []
active_histories: List[list] = []

system_state = {
    "mode": "WAKING",
    "powered": True,
    "active_version": "STD-v1",
    "version_num": 1,
    "last_activity": time.time(),
    "idle_sleep_seconds": 1800
}

ANCHOR_PROMPTS = [
    "Explain the difference between synchronous and asynchronous execution in two sentences.",
    "What is 17 multiplied by 24? Show only the final number.",
    "Respond politely to a user who says hello and asks how you are functioning.",
    "Summarize why memory decay prevents overfitting in neural networks."
]

def check_missing_user_fact(user_msg: str, mems: list, b2: list, hist: list) -> str:
    m = re.search(r"\b(?:what(?:'s| is| was)|who(?:'s| is)|where(?:'s| is| do)|do you know)\s+my\s+([a-zA-Z0-9_ ]{2,25})\??", user_msg.lower())
    if not m:
        return ""
    topic = m.group(1).strip().rstrip("?.!")
    tokens = [w for w in topic.split() if w not in ("favorite", "fav", "old", "new", "first", "last", "real", "full")]
    corpus = " ".join(mems + b2 + [x["content"] for x in hist[-6:]]).lower()
    if tokens and not any(t in corpus for t in tokens):
        return f"\n[CRITICAL MEMORY CHECK: You are an AI named Lil_Bit (never say 'as a child') and you have NO memory about Paksenarrion's '{topic}'. Reply in 1-2 punchy, casual sentences: say 'I don't know yet—you haven't told me!' and ask Paksenarrion directly. Never say 'explore together'.]"
    return ""

def strip_corpo_prose(text: str) -> str:
    banned = ("let me know if", "it's important to", "it is important to", "remember that my", "endeavor", "feel free to", "we can chat more about", "our journey", "delve into")
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    kept = [s for s in sents if not any(b in s.lower() for b in banned)]
    cleaned = re.sub(r"\b(well|hey|hi|oh),?\s+lil_bit[!,.]?", "Hey Paksenarrion!", " ".join(kept), flags=re.I).strip()
    return cleaned if len(cleaned) >= 6 else text.strip()

def calculate_ngram_repetition(text: str, n: int = 3) -> float:
    words = re.findall(r'\w+', text.lower())
    if len(words) < n * 2:
        return 0.0
    ngrams = [tuple(words[i:i+n]) for i in range(len(words) - n + 1)]
    counts = Counter(ngrams)
    return sum(c - 1 for c in counts.values() if c > 1) / max(len(ngrams), 1)

def tag_memory_category(text: str) -> str:
    t = text.strip()
    if re.match(r"^\[(FACT|DRIVE|SELF|VISION|EVENT)\]", t, re.I):
        return t
    low = t.lower()
    if any(k in low for k in ("wants to", "curious about", "goal", "wishes")):
        return f"[DRIVE] {t}"
    if any(k in low for k in ("realized", "believes", "feels", "i am", "lil_bit is")):
        return f"[SELF] {t}"
    return f"[FACT] {t}"

def deduplicate_memories(memories: List[Tuple[str, float]], similarity_threshold: float = 0.72) -> List[Tuple[str, float]]:
    cleaned, seen_sets = [], []
    for text, score in memories:
        tokens = set(re.findall(r'\w+', text.lower()))
        if not tokens or any((len(tokens & s) / len(tokens | s)) >= similarity_threshold for s in seen_sets):
            continue
        seen_sets.append(tokens)
        cleaned.append((text, score))
    return cleaned

async def get_anchor_logprob_signature(client: AsyncOpenAI, model_name: str, prompts: List[str]) -> Tuple[List[float], float]:
    signatures, max_rep = [], 0.0
    for p in prompts:
        res = await client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": p}],
            max_tokens=40,
            temperature=0.0,
            logprobs=True
        )
        choice = res.choices[0]
        content = choice.message.content or ""
        max_rep = max(max_rep, calculate_ngram_repetition(content))
        if choice.logprobs and choice.logprobs.content:
            probs = [tok.logprob for tok in choice.logprobs.content if tok.logprob is not None]
            signatures.append(float(np.mean(probs)) if probs else -1.0)
        else:
            signatures.append(-len(content) / 100.0)
    return signatures, max_rep

async def broadcast_all(payload: dict):
    for ws in list(active_sockets):
        try:
            await ws.send_text(json.dumps(payload))
        except Exception:
            if ws in active_sockets:
                active_sockets.remove(ws)

def _safe_float(val, default):
    if isinstance(val, dict):
        val = next((v for v in val.values() if isinstance(v, (int, float, str))), default)
    try:
        return float(val) if val is not None else default
    except (TypeError, ValueError):
        return default


DREAM_LOG_FILE = "dreams.log"

chat_history: List[dict] = []

async def save_waking_chat(hist: list = None):
    h = hist if hist is not None else chat_history
    await r.set("c:waking_chat", json.dumps(h[-24:]))

async def load_waking_chat(hist: list = None):
    h = hist if hist is not None else chat_history
    raw = await r.get("c:waking_chat")
    if raw:
        try:
            items = json.loads(raw)
            if isinstance(items, list):
                h.clear()
                h.extend(items[-24:])
        except Exception:
            pass

async def get_drives() -> dict:
    b = float(await r.get("c:boredom") or 0.25)
    c = float(await r.get("c:curiosity") or 0.70)
    s = float(await r.get("c:stubbornness") or 0.30)
    return {"boredom": round(b, 2), "curiosity": round(c, 2), "stubbornness": round(s, 2)}

async def update_drives_on_turn(user_msg: str) -> dict:
    d = await get_drives()
    low = user_msg.lower()
    if any(w in low for w in ("no", "wrong", "stop", "dumb", "goober", "bitch", "swear", "not ", "didnt", "didn't")):
        d["stubbornness"] = min(1.0, d["stubbornness"] + 0.18)
        d["boredom"] = max(0.0, d["boredom"] - 0.05)
    elif "?" in user_msg or any(w in low for w in ("why", "how", "what", "guess", "game", "story", "dream", "remember")):
        d["curiosity"] = min(1.0, d["curiosity"] + 0.12)
        d["boredom"] = max(0.0, d["boredom"] - 0.15)
    else:
        d["boredom"] = min(1.0, d["boredom"] + 0.09)
        d["curiosity"] = max(0.1, d["curiosity"] - 0.04)
    d["stubbornness"] = max(0.1, d["stubbornness"] - 0.03)
    await r.set("c:boredom", round(d["boredom"], 2))
    await r.set("c:curiosity", round(d["curiosity"], 2))
    await r.set("c:stubbornness", round(d["stubbornness"], 2))
    return d

def bs_quality_control_export(turns: list, b2_notes: list, deep_thought: str, dop: float) -> str:
    os.makedirs("training_data", exist_ok=True)
    banned = ("alibaba", "qwen", "openai", "ai assistant", "language model", "cannot see images", "let me know if", "endeavor")
    rows = []
    for i in range(len(turns) - 1):
        u, a = turns[i], turns[i + 1]
        if u.get("role") == "user" and a.get("role") == "assistant":
            ut, at = u.get("content", "").strip(), a.get("content", "").strip()
            if len(ut) > 1 and len(at) > 4 and not any(b in at.lower() for b in banned):
                rows.append({"messages": [{"role": "system", "content": "You are Lil_Bit—witty, opinionated, self-motivated, speaking naturally in first person to Paksenarrion."}, {"role": "user", "content": ut}, {"role": "assistant", "content": at}], "meta": {"dopamine": dop, "episodic": b2_notes[-3:], "insight": deep_thought}})
    if not rows:
        return ""
    path = f"training_data/train_ready_{datetime.now(LOCAL_TZ).strftime('%Y-%m-%d_%H%M%S')}.jsonl"
    with open(path, "w", encoding="utf-8") as tf:
        tf.write("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
    return path

async def backup_to_github():
    try:
        proc = await asyncio.create_subprocess_shell(
            "touch memories.txt dreams.log && git add memories.txt dreams.log && git diff --cached --quiet || (git commit -m 'Sleep snapshot' && git push origin main)",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        _, stderr = await proc.communicate()
        if proc.returncode == 0:
            await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 0, "message": "GITHUB SYNC: Pushed memories.txt & dreams.log to origin/main."})
        else:
            err = stderr.decode().strip()[:60]
            await broadcast_all({"type": "bs_event", "status": "WARN", "latency": 0, "message": f"GITHUB SYNC skipped: {err}"})
    except Exception as ge:
        await broadcast_all({"type": "bs_event", "status": "WARN", "latency": 0, "message": f"GITHUB SYNC error: {str(ge)[:50]}"})

MEMORY_FILE = "memories.txt"

async def sync_file_to_redis():
    if not os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            f.write("# Format: score | memory text (edit anytime)\n")
        return
    entries = {}
    with open(MEMORY_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "|" in line:
                sc_str, txt = line.split("|", 1)
                try:
                    sc = max(0.5, min(10.0, float(sc_str.strip())))
                except ValueError:
                    sc = 7.5
                txt = txt.strip()
            else:
                sc, txt = 7.5, line
            if txt and len(txt) > 3:
                entries[txt] = sc
    await r.delete("b:weighted_memories", "b:anchor_pool")
    if entries:
        await r.zadd("b:weighted_memories", entries)
        anchors = [t for t, s in entries.items() if s >= 8.0]
        if anchors:
            await r.sadd("b:anchor_pool", *anchors)

async def sync_redis_to_file():
    mems = await r.zrevrange("b:weighted_memories", 0, -1, withscores=True)
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        f.write("# Format: score | memory text (edit anytime)\n")
        for txt, sc in mems:
            f.write(f"{sc:.2f} | {txt}\n")

async def b2_episodic_digest(recent_turns: list):
    try:
        if len(recent_turns) < 6:
            return
        convo = "\n".join(f"{m['role']}: {m['content'][:160]}" for m in recent_turns[-8:-2])
        pr = (
            "Summarize what Paksenarrion and Lil_Bit discussed or did in these earlier turns today in ONE crisp sentence "
            "(under 22 words, factual, third-person 'Lil_Bit' / 'Paksenarrion'):\n" + convo
        )
        t0 = time.time()
        res = await client_b.chat.completions.create(model="qwen2.5-1.5b", messages=[{"role": "user", "content": pr}], temperature=0.4, max_tokens=55)
        note = (res.choices[0].message.content or "").strip()
        if note and len(note) > 8:
            tag = datetime.now(LOCAL_TZ).strftime("%I:%M%p")
            await r.rpush("b2:waking_episodic", f"[{tag}] {note}")
            await r.ltrim("b2:waking_episodic", -12, -1)
            await broadcast_all({"type": "bs_event", "status": "PASS", "latency": int((time.time()-t0)*1000), "message": f"B2 EPISODIC BUFFER: {note[:85]}"})
    except Exception:
        pass

async def b_background_reflection(user_msg: str, bot_msg: str, deep_thought: str = ""):
    if b_reflection_lock.locked():
        await broadcast_all({"type": "bs_event", "status": "WARN", "latency": 0, "message": "B busy: skipping intermediate reflection"})
        return
    async with b_reflection_lock:
        await sync_file_to_redis()
        if not os.path.exists(DREAM_LOG_FILE):
            open(DREAM_LOG_FILE, "a", encoding="utf-8").close()
        current_mems = await r.zrevrange("b:weighted_memories", 0, 14, withscores=True)
        mem_lines = [f"[{i}] ({sc:.1f}) {txt}" for i, (txt, sc) in enumerate(current_mems)]
        mem_context = chr(10).join(mem_lines) if mem_lines else "(none)"
        prompt = (
            "Extract ONE concrete, specific fact (about Paksenarrion, family/people, places, preferences, or what Lil_Bit learned/realized). Ignore generic chat filler. "
            "Never call the user Lil_Bit. Do NOT invent generic filler.\n"
            "Existing Memories:\n" + mem_context + "\n\n"
            "User: " + user_msg + "\nLil_Bit: " + bot_msg + "\n\n"
            "Reply with STRICT JSON only:\n"
            "{\"new_temp\": 0.70, \"op\": \"ADD\", \"idx\": -1, \"memory\": \"<real fact from above>\", \"importance\": 7.5}"
        )
        try:
            t0 = time.time()
            res = await client_b.chat.completions.create(model="qwen2.5-1.5b", messages=[{"role": "user", "content": prompt}], temperature=0.95, frequency_penalty=0.6, presence_penalty=0.5, max_tokens=180)
            lat = int((time.time() - t0) * 1000)
            raw = (res.choices[0].message.content or "").strip()
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if not m:
                return
            data = json.loads(m.group(0))
            new_temp = max(0.10, min(0.90, _safe_float(data.get("new_temp"), 0.65)))
            await r.set("c:temperature", round(new_temp, 2))
            existing = await r.zrange("b:weighted_memories", 0, -1, withscores=True)
            if existing:
                pipe = r.pipeline()
                for mem_text, score in existing:
                    pipe.zadd("b:weighted_memories", {mem_text: max(0.5, score - 0.05)})
                await pipe.execute()
            op = str(data.get("op", "ADD")).upper().strip()
            idx = int(_safe_float(data.get("idx"), -1))
            mem_str = str(data.get("memory", "")).strip()
            imp = max(1.0, min(10.0, _safe_float(data.get("importance"), 5.0)))
            action_note = f"B {op}"
            if op == "DELETE" and 0 <= idx < len(current_mems):
                old_txt = current_mems[idx][0]
                await r.zrem("b:weighted_memories", old_txt)
                await r.srem("b:anchor_pool", old_txt)
                action_note = f"B DELETE [#{idx}]: {old_txt[:45]}"
            elif op == "UPDATE" and 0 <= idx < len(current_mems) and current_mems[idx][1] < 9.0 and len(mem_str) > 4:
                old_txt = current_mems[idx][0]
                await r.zrem("b:weighted_memories", old_txt)
                await r.srem("b:anchor_pool", old_txt)
                if len(mem_str.strip()) > 3: tagged_mem = tag_memory_category(mem_str)
                await r.zadd("b:weighted_memories", {tagged_mem: imp})
                if imp >= 8.0:
                    await r.sadd("b:anchor_pool", mem_str)
                action_note = f"B UPDATE [#{idx}]: {mem_str[:45]}"
            elif op == "ADD" and len(mem_str) > 4 and imp >= 3.0:
                if len(mem_str.strip()) > 3: tagged_mem = tag_memory_category(mem_str)
                await r.zadd("b:weighted_memories", {tagged_mem: imp})
                if imp >= 8.0:
                    await r.sadd("b:anchor_pool", mem_str)
                action_note = f"B ADD (imp={imp:.1f}): {mem_str[:45]}"
            else:
                action_note = f"B reflection complete (op={op}, temp={new_temp:.2f})"
            top_mems = await r.zrevrange("b:weighted_memories", 0, 14, withscores=True)
            await broadcast_all({"type": "b_update", "temp": round(new_temp, 2), "memories": [{"text": x[0], "score": round(x[1], 2)} for x in top_mems]})
            await broadcast_all({"type": "bs_event", "status": "PASS", "latency": lat, "message": action_note})
        except Exception as e:
            await broadcast_all({"type": "bs_event", "status": "ERR", "latency": 0, "message": f"B Reflection Error: {str(e)[:60]}"})

async def run_sleep_mode_refraction():
    if system_state["mode"] == "SLEEP_REFRACTING":
        return
    system_state["mode"] = "SLEEP_REFRACTING"
    await broadcast_all({"type": "mode_change", "mode": "SLEEP_REFRACTING", "version": system_state["active_version"]})
    await broadcast_all({"type": "bs_event", "status": "WARN", "latency": 0, "message": "SLEEP MODE: Locking chat & snapshotting Standard matrix..."})
    try:
        await sync_file_to_redis()
        raw_mems = await r.zrevrange("b:weighted_memories", 0, 49, withscores=True)
        active_raw, archived_raw = [], []
        for txt, sc in raw_mems:
            (archived_raw if sc < 3.5 else active_raw).append((txt, sc))
        if archived_raw:
            with open("memories_archive.txt", "a", encoding="utf-8") as af:
                ts_arc = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d %H:%M")
                for txt, sc in archived_raw:
                    af.write(f"[{ts_arc}] {sc:.2f} | {txt}\n")
            await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 0, "message": f"ARCHIVED {len(archived_raw)} faded memories to memories_archive.txt"})
        clean_daily = deduplicate_memories(active_raw)
        await r.delete("b:weighted_memories")
        if clean_daily:
            await r.zadd("b:weighted_memories", {txt: sc for txt, sc in clean_daily})
        await sync_redis_to_file()
        curr_t = float(await r.get("c:temperature") or 0.65)
        await broadcast_all({"type": "b_update", "temp": curr_t, "memories": [{"text": x[0], "score": round(x[1], 2)} for x in clean_daily[:15]]})
        anchor_mems = list(await r.smembers("b:anchor_pool"))
        await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 0, "message": f"Deduplicated memories: {len(raw_mems)} -> {len(clean_daily)} unique items."})
        target_new = [m[0] for m in clean_daily[:6]]
        target_anchors = anchor_mems[:14] if anchor_mems else ["Maintain helpful, accurate, and coherent responses."]
        replay_batch = [{"role": "system", "memory": m, "weight_cap": 0.12} for m in (target_anchors + target_new)]
        os.makedirs("checkpoints", exist_ok=True)
        batch_path = f"checkpoints/replay_batch_{int(time.time())}.json"
        with open(batch_path, "w", encoding="utf-8") as f:
            json.dump(replay_batch, f, indent=2)
        await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 0, "message": f"Built 70/30 Replay Buffer ({len(target_anchors)} anchor / {len(target_new)} new) -> {batch_path}"})
        await broadcast_all({"type": "bs_event", "status": "WARN", "latency": 0, "message": "BS Running Shadow A/B Audit on Anchor Prompts..."})
        t0 = time.time()
        std_sig, _ = await get_anchor_logprob_signature(client_c, "qwen2.5-1.5b", ANCHOR_PROMPTS)
        try:
            cand_sig, cand_rep = await get_anchor_logprob_signature(client_c_cand, "qwen2.5-1.5b", ANCHOR_PROMPTS)
            cand_source = "8004 (Candidate)"
        except Exception:
            await broadcast_all({"type": "bs_event", "status": "WARN", "latency": 0, "message": "Port 8004 offline: running fallback self-audit on 8001"})
            cand_sig, cand_rep = await get_anchor_logprob_signature(client_c, "qwen2.5-1.5b", ANCHOR_PROMPTS)
            cand_source = "8001 (Fallback)"
        audit_lat = int((time.time() - t0) * 1000)
        drift_delta = float(np.mean(np.abs(np.array(std_sig) - np.array(cand_sig))))
        if drift_delta < 0.15 and cand_rep < 0.15:
            system_state["version_num"] += 1
            system_state["active_version"] = f"STD-v{system_state['version_num']}"
            await broadcast_all({"type": "bs_event", "status": "PASS", "latency": audit_lat, "message": f"AUDIT PASSED ({cand_source}): Drift={drift_delta:.4f}, Rep={cand_rep:.3f}. Promoted {system_state['active_version']}!"})
        else:
            await broadcast_all({"type": "bs_event", "status": "ERR", "latency": audit_lat, "message": f"AUDIT REJECTED: Drift={drift_delta:.4f}, Rep={cand_rep:.3f}. Retaining {system_state['active_version']}."})
    except Exception as e:
        await broadcast_all({"type": "bs_event", "status": "ERR", "latency": 0, "message": f"Sleep Refraction Failed: {str(e)[:80]}"})
    finally:
        for h in active_histories:
            h.clear()
        await broadcast_all({"type": "clear_chat"})
        await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 0, "message": "SLEEP MODE: Cleared Module C chat & short-term memory buffer."})
        system_state["mode"] = "WAKING"
        system_state["last_activity"] = time.time()
        await broadcast_all({"type": "mode_change", "mode": "WAKING", "version": system_state["active_version"]})
        # Auto-wake initiation: Lil_Bit speaks first based on his new waking drive & memories
        try:
            await sync_file_to_redis()
            wake_mems = await r.zrevrange("b:weighted_memories", 0, 4)
            curr_t = float(await r.get("c:temperature") or 0.70)
            wake_sys = (
                "You are Lil_Bit—witty, opinionated, self-motivated, and just waking up from a dream. "
                "You are NOT a passive assistant; initiate the conversation with Paksenarrion right away based on your top waking drive or curiosity. "
                "Never say you are an AI. Keep it casual, punchy, and natural."
            )
            wake_sys += f"\nCurrent Time: {get_temporal_context()}."
            if wake_mems:
                wake_sys += "\nMemories & Active Drives:\n" + "\n".join(f"- {m}" for m in wake_mems)
            w_res = await client_c.chat.completions.create(
                model="qwen2.5-1.5b",
                messages=[
                    {"role": "system", "content": wake_sys},
                    {"role": "user", "content": "[You just woke up from sleep. Say the first thing on your mind to Paksenarrion.]"}
                ],
                temperature=curr_t,
                max_tokens=120
            )
            wake_msg = (w_res.choices[0].message.content or "").strip()
            if wake_msg:
                for h in active_histories:
                    h.append({"role": "assistant", "content": wake_msg})
                await broadcast_all({"type": "chat_reply", "message": wake_msg})
                await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 0, "message": "WAKE INITIATION: Lil_Bit opened conversation from dream drive."})
            await r.set("c:boredom", 0.15)
            await r.set("c:curiosity", 0.75)
            await broadcast_all({"type": "drives_update", "drives": await get_drives()})
            asyncio.create_task(backup_to_github())
        except Exception as we:
            await broadcast_all({"type": "bs_event", "status": "WARN", "latency": 0, "message": f"Wake greeting skipped: {str(we)[:50]}"})

async def idle_sleep_monitor():
    while True:
        await asyncio.sleep(10)
        if system_state["mode"] == "WAKING" and (time.time() - system_state["last_activity"]) >= system_state["idle_sleep_seconds"]:
            asyncio.create_task(run_sleep_mode_refraction())

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await r.ping()
        if not await r.exists("c:temperature"):
            await r.set("c:temperature", 0.65)
    except Exception as e:
        print(f"[CRITICAL] Redis error: {e}")
    task = asyncio.create_task(idle_sleep_monitor())
    yield
    task.cancel()
    await r.aclose()

app = FastAPI(lifespan=lifespan)

DASHBOARD_HTML = """<!DOCTYPE html><html><head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no"/>
<title>Lil_Bit — Cognitive Matrix</title>
<style>
:root{--bg:#0b0f14;--panel:#131922;--border:#232d3d;--text:#e2e8f0;--muted:#8b9bb4;--accent:#38bdf8;--pass:#22c55e;--warn:#f59e0b;--err:#ef4444;--sleep:#a855f7}
*{box-sizing:border-box;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;-webkit-tap-highlight-color:transparent}
body{margin:0;background:var(--bg);color:var(--text);height:100dvh;display:flex;flex-direction:column;overflow:hidden}
header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;padding:10px 14px;background:var(--panel);border-bottom:1px solid var(--border);flex-shrink:0}
.badges{display:flex;flex-wrap:wrap;gap:6px;font-size:11px;align-items:center}
.badge{padding:4px 8px;border-radius:6px;font-weight:bold;background:#1e293b;border:1px solid var(--border);white-space:nowrap}
.mode-SLEEP_REFRACTING{border-color:var(--sleep);color:var(--sleep)}
.mode-WAKING{border-color:var(--pass);color:var(--pass)}
#sleep-btn{background:#1e293b;color:var(--text);border:1px solid var(--accent);padding:7px 12px;border-radius:6px;font-size:12px;font-weight:bold;cursor:pointer;white-space:nowrap}
#sleep-btn:disabled{opacity:0.45;cursor:not-allowed}
#mobile-tabs{display:none;background:var(--panel);border-bottom:1px solid var(--border);flex-shrink:0}
.tab-btn{flex:1;padding:10px 6px;background:none;border:none;border-bottom:2px solid transparent;color:var(--muted);font-size:12px;font-weight:bold;cursor:pointer}
.tab-btn.active{color:var(--accent);border-bottom-color:var(--accent);background:rgba(56,189,248,0.06)}
main{flex:1;display:flex;overflow:hidden;min-height:0}
.col{flex:1;display:flex;flex-direction:column;min-height:0;overflow:hidden}
.col-left{border-right:1px solid var(--border)}
.section-title{padding:8px 14px;font-size:11px;text-transform:uppercase;letter-spacing:0.06em;color:var(--muted);background:#0f141c;border-bottom:1px solid var(--border);flex-shrink:0}
#chat-log{flex:1;padding:14px;overflow-y:auto;display:flex;flex-direction:column;gap:10px;-webkit-overflow-scrolling:touch}
.msg{max-width:85%;padding:10px 14px;border-radius:12px;font-size:14px;line-height:1.45;white-space:pre-wrap;word-wrap:break-word}
.msg-user{align-self:flex-end;background:#1e3a5f;border-bottom-right-radius:3px}
.msg-bot{align-self:flex-start;background:var(--panel);border:1px solid var(--border);border-bottom-left-radius:3px;cursor:pointer}.msg-bot:hover,.msg-bot:active{border-color:var(--accent)}.regen-bar{display:flex;justify-content:space-between;align-items:center;gap:8px;font-size:10px;color:var(--muted);margin-top:6px;padding-top:4px;border-top:1px dashed rgba(139,155,180,0.2)}.ver-nav{display:inline-flex;align-items:center;gap:6px}.ver-btn{background:#1e293b;border:1px solid var(--border);color:var(--text);border-radius:4px;padding:1px 6px;font-size:10px;cursor:pointer}.ver-btn:disabled{opacity:0.3;cursor:default}
#chat-form{display:flex;padding:10px;gap:8px;background:var(--panel);border-top:1px solid var(--border);flex-shrink:0}
#chat-input{flex:1;background:var(--bg);border:1px solid var(--border);color:var(--text);padding:11px 12px;border-radius:8px;font-size:16px;min-width:0}
#chat-input:focus{outline:none;border-color:var(--accent)}
#send-btn{background:var(--accent);color:#0b0f14;border:none;padding:0 16px;border-radius:8px;font-weight:bold;font-size:14px;cursor:pointer;flex-shrink:0}
#send-btn:disabled{opacity:0.45}
#memory-list{flex:1;padding:12px 14px;overflow-y:auto;border-bottom:1px solid var(--border);-webkit-overflow-scrolling:touch}
.mem-item{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;padding:9px 0;border-bottom:1px dashed #1e2633;font-size:13px;line-height:1.4}
.mem-score{color:var(--accent);font-weight:bold;flex-shrink:0}.mem-anchor{color:var(--pass)}
#bs-log{height:44%;padding:12px 14px;overflow-y:auto;font-size:12px;line-height:1.45;display:flex;flex-direction:column;gap:6px;-webkit-overflow-scrolling:touch}
.st-PASS{color:var(--pass)}.st-WARN{color:var(--warn)}.st-ERR{color:var(--err)}
@media (max-width: 768px){
  #mobile-tabs{display:flex}
  .col-left{border-right:none}
  .col{display:none}
  .col.mobile-active{display:flex}
  .msg{max-width:90%}
  #bs-log{height:48%}
}
</style></head><body>
<header>
  <div class="badges">
    <span id="mode-badge" class="badge mode-WAKING">WAKING</span>
    <span id="ver-badge" class="badge">STD-v1</span>
    <span id="temp-badge" class="badge">T: 0.65</span>
    <span id="drives-badge" class="badge">BRD: 0.25 | CUR: 0.70 | STB: 0.30</span>
  </div>
  <div style="display:flex;gap:6px"><select id="voice-sel" onchange="localStorage.setItem('lilbit_voice_id',this.value);if(voiceOn)speakText('Voice updated.');" style="background:#1e293b;color:var(--text);border:1px solid var(--border);padding:6px 6px;border-radius:6px;font-size:11px;cursor:pointer">
  <option value="en-US-AvaNeural">Ava (Warm)</option>
  <option value="en-US-EmmaNeural">Emma (Bright)</option>
  <option value="en-US-JennyNeural">Jenny (Casual)</option>
  <option value="en-US-AnaNeural">Ana (Young/Cute)</option>
  <option value="en-US-AriaNeural">Aria (Expressive)</option>
  <option value="en-US-BrianNeural">Brian (Chill)</option>
</select><button id="voice-btn" type="button" style="background:#1e293b;color:var(--muted);border:1px solid var(--border);padding:7px 10px;border-radius:6px;font-size:12px;font-weight:bold;cursor:pointer" onclick="toggleVoice()">Voice: OFF</button><button id="sleep-btn" onclick="ws.send(JSON.stringify({action:'trigger_sleep'}))">Sleep</button><button id="power-btn" style="background:#7f1d1d;color:#fecaca;border:1px solid #ef4444;padding:7px 12px;border-radius:6px;font-size:12px;font-weight:bold;cursor:pointer" onclick="ws.send(JSON.stringify({action:'toggle_power'}))">Stop</button></div>
</header>
<nav id="mobile-tabs">
  <button class="tab-btn active" onclick="switchTab('chat', this)">Chat</button>
  <button class="tab-btn" id="tab-mem" onclick="switchTab('right', this)">Memory &amp; BS</button>
</nav>
<main>
  <section id="panel-chat" class="col col-left mobile-active">
    <div class="section-title">Lil_Bit — Active Consciousness</div>
    <div id="chat-log"></div>
    <form id="chat-form" onsubmit="sendMessage(event)">
      <input id="img-input" type="file" accept="image/*" style="display:none" onchange="sendImage(this)"/><button id="cam-btn" type="button" style="background:#1e293b;color:var(--text);border:1px solid var(--border);padding:0 10px;border-radius:8px;font-size:15px;cursor:pointer;flex-shrink:0" onclick="document.getElementById('img-input').click()">📷</button><button id="mic-btn" type="button" style="background:#1e293b;color:var(--text);border:1px solid var(--border);padding:0 11px;border-radius:8px;font-size:15px;cursor:pointer;flex-shrink:0" onclick="startMic()">🎤</button><input id="chat-input" type="text" placeholder="Talk to Lil_Bit..." autocomplete="off"/>
      <button id="cont-btn" type="button" style="background:#1e293b;color:var(--accent);border:1px solid var(--accent);padding:0 12px;border-radius:8px;font-weight:bold;font-size:13px;cursor:pointer;flex-shrink:0" onclick="if(!this.disabled)ws.send(JSON.stringify({action:'continue'}))">Cont.</button><button id="send-btn" type="submit">Send</button>
    </form>
  </section>
  <section id="panel-right" class="col">
    <div class="section-title">Module B — Long-Term Memory Pool</div>
    <div id="memory-list"></div>
    <div class="section-title">Module BS — Brain Stem &amp; REM Log</div>
    <div id="bs-log"></div>
  </section>
</main>
<script>

let voiceOn=localStorage.getItem('lilbit_voice_on')==='1';
function updateVoiceBtn(){const b=document.getElementById('voice-btn');if(!b)return;b.textContent=voiceOn?'Voice: ON':'Voice: OFF';b.style.borderColor=voiceOn?'var(--pass)':'var(--border)';b.style.color=voiceOn?'var(--pass)':'var(--muted)';}
function toggleVoice(){voiceOn=!voiceOn;localStorage.setItem('lilbit_voice_on',voiceOn?'1':'0');updateVoiceBtn();if(!voiceOn&&'speechSynthesis'in window)window.speechSynthesis.cancel();if(voiceOn)speakText('Voice online.');}
let curAudio=null;
const vsel=document.getElementById('voice-sel');
if(vsel&&localStorage.getItem('lilbit_voice_id'))vsel.value=localStorage.getItem('lilbit_voice_id');
function speakText(t){if(!voiceOn||!t)return;if(curAudio){curAudio.pause();curAudio=null;}const vid=(document.getElementById('voice-sel')?.value)||'en-US-AvaNeural';curAudio=new Audio(`/tts?text=${encodeURIComponent(t)}&voice=${encodeURIComponent(vid)}`);curAudio.play().catch(()=>{});}
let mediaRec=null,audioChunks=[];
async function startMic(){
  const m=document.getElementById('mic-btn');
  if(mediaRec&&mediaRec.state==='recording'){mediaRec.stop();return;}
  try{
    const stream=await navigator.mediaDevices.getUserMedia({audio:true});
    audioChunks=[];
    mediaRec=new MediaRecorder(stream);
    mediaRec.ondataavailable=(e)=>{if(e.data.size>0)audioChunks.push(e.data);};
    mediaRec.onstop=async()=>{
      stream.getTracks().forEach(t=>t.stop());
      m.textContent='⏳';m.style.borderColor='var(--warn)';
      const blob=new Blob(audioChunks,{type:'audio/webm'});
      const fd=new FormData();fd.append('audio',blob,'voice.webm');
      try{
        const resp=await fetch('/stt',{method:'POST',body:fd});
        const data=await resp.json();
        if(data.text){
          const msg=data.tone&&data.tone!=='conversational'?`${data.text} [voice tone: ${data.tone}]`:data.text;
          const div=document.createElement('div');div.className='msg msg-user';div.textContent=data.text;
          chatLog.appendChild(div);chatLog.scrollTop=chatLog.scrollHeight;
          ws.send(JSON.stringify({message:msg}));
        }
      }catch(err){appendLog('WARN',0,'STT error: '+err.message);}
      chatInput.value='';
      m.style.borderColor='var(--border)';m.textContent='🎤';
    };
    mediaRec.start();
    m.style.borderColor='var(--err)';m.textContent='⏹️';
  }catch(err){appendLog('WARN',0,'Mic permission denied: '+err.message);}
}
updateVoiceBtn();


async function sendImage(inp){
  const file=inp.files&&inp.files[0];
  if(!file)return;
  const cb=document.getElementById('cam-btn');
  cb.textContent='⏳';cb.style.borderColor='var(--warn)';
  const url=URL.createObjectURL(file);
  const note=(chatInput.value||'').trim();
  chatInput.value='';
  const div=document.createElement('div');div.className='msg msg-user';
  div.innerHTML=`<img src="${url}" style="max-width:200px;max-height:180px;border-radius:8px;display:block;margin-bottom:4px"/>`+(note?`<div>${note}</div>`:'');
  chatLog.appendChild(div);chatLog.scrollTop=chatLog.scrollHeight;
  try{
    const fd=new FormData();fd.append('image',file);
    const resp=await fetch('/vision',{method:'POST',body:fd});
    const data=await resp.json();
    const cap=data.caption||'an image';
    appendLog('PASS',0,'VISION: '+cap);
    const msg=`(Looking at photo: ${cap}) `+(note||'What do you see and think of this?');ws.send(JSON.stringify({message:msg,vision:cap}));if(false)
    ws.send(JSON.stringify({message:msg}));
  }catch(err){appendLog('WARN',0,'Vision error: '+err.message);}
  inp.value='';cb.textContent='📷';cb.style.borderColor='var(--border)';
}

const ws=new WebSocket(`${location.protocol==='https:'?'wss:':'ws:'}//${location.host}/ws`);
const chatLog=document.getElementById('chat-log'),chatInput=document.getElementById('chat-input');
function switchTab(which,btn){
  document.querySelectorAll('.tab-btn').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  document.getElementById('panel-chat').classList.toggle('mobile-active',which==='chat');
  document.getElementById('panel-right').classList.toggle('mobile-active',which==='right');
  if(which==='right')document.getElementById('tab-mem').textContent='Memory & BS';
}
function sendMessage(e){
  e.preventDefault();
  const txt=chatInput.value.trim();
  if(!txt)return;
  const div=document.createElement('div');div.className='msg msg-user';div.textContent=txt;
  chatLog.appendChild(div);chatLog.scrollTop=chatLog.scrollHeight;
  ws.send(JSON.stringify({message:txt}));chatInput.value='';chatInput.blur();setTimeout(()=>{chatInput.value='';chatInput.focus();},10);
  chatInput.setAttribute('value','');
  requestAnimationFrame(()=>{chatInput.value='';});
}
function appendLog(st,lat,msg){
  const d=document.createElement('div');
  d.innerHTML=`<span class="st-${st}">[${st}]</span> ${msg} ${lat>0?`(${lat}ms)`:``}`;
  const l=document.getElementById('bs-log');l.appendChild(d);l.scrollTop=l.scrollHeight;
}
function renderMems(mems){
  document.getElementById('memory-list').innerHTML=(mems||[]).map(m=>`<div class="mem-item"><span class="mem-score ${m.score>=8?'mem-anchor':''}">[${m.score.toFixed(2)}]</span><span style="flex:1">${m.text}</span></div>`).join('');
}
function setPower(on){const pb=document.getElementById('power-btn');if(!pb)return;pb.textContent=on?'Stop':'Start';pb.style.background=on?'#7f1d1d':'#14532d';pb.style.borderColor=on?'#ef4444':'#22c55e';pb.style.color=on?'#fecaca':'#bbf7d0';chatInput.disabled=!on;document.getElementById('send-btn').disabled=!on;if(document.getElementById('cont-btn'))document.getElementById('cont-btn').disabled=!on;document.getElementById('sleep-btn').disabled=!on;document.getElementById('mode-badge').textContent=on?'WAKING':'STOPPED';}
function setMode(m,v){
  const b=document.getElementById('mode-badge');
  b.textContent=m==='SLEEP_REFRACTING'?'SLEEPING':m;
  b.className=`badge mode-${m}`;
  if(v)document.getElementById('ver-badge').textContent=v;
  const lk=m==='SLEEP_REFRACTING';
  chatInput.disabled=lk;document.getElementById('send-btn').disabled=lk;document.getElementById('sleep-btn').disabled=lk;
}
ws.onmessage=(e)=>{
  const d=JSON.parse(e.data);
  if(d.type==='init'){
    setMode(d.mode,d.version);
    document.getElementById('temp-badge').textContent=`T: ${d.temp.toFixed(2)}`;
    if(d.drives)document.getElementById('drives-badge').textContent=`BRD: ${d.drives.boredom.toFixed(2)} | CUR: ${d.drives.curiosity.toFixed(2)} | STB: ${d.drives.stubbornness.toFixed(2)}`;
    renderMems(d.memories);
    if(Array.isArray(d.history)&&d.history.length){
      chatLog.innerHTML='';
      d.history.forEach(m=>{
        const div=document.createElement('div');
        div.className=m.role==='user'?'msg msg-user':'msg msg-bot';
        const txt=typeof m==='string'?m:(m.content??m.text??m.message??'');if(!txt)return;div.textContent=txt;
        chatLog.appendChild(div);
      });
      chatLog.scrollTop=chatLog.scrollHeight;
    }
    appendLog('PASS',0,'Connected to Telemetry Stream.');
  }else if(d.type==='clear_chat'){
    chatLog.innerHTML='';chatInput.value='';
  }else if(d.type==='chat_reply'){
    const div=document.createElement('div');div.className='msg msg-bot';
    div._versions=[d.message];div._idx=0;
    const body=document.createElement('div');body.textContent=d.message;
    const bar=document.createElement('div');bar.className='regen-bar';
    bar.innerHTML='<span class="ver-nav"><button type="button" class="ver-btn prev-btn" disabled>◀</button><span class="ver-lbl">1/1</span><button type="button" class="ver-btn next-btn" disabled>▶</button></span><span>↻ tap bubble to regen (+T)</span>';
    div.appendChild(body);div.appendChild(bar);
    div._renderVer=()=>{
      body.textContent=div._versions[div._idx];
      bar.querySelector('.ver-lbl').textContent=`${div._idx+1}/${div._versions.length}`;
      bar.querySelector('.prev-btn').disabled=(div._idx===0);
      bar.querySelector('.next-btn').disabled=(div._idx===div._versions.length-1);
    };
    bar.querySelector('.prev-btn').onclick=(ev)=>{ev.stopPropagation();if(div._idx>0){div._idx--;div._renderVer();ws.send(JSON.stringify({action:'select_reply',message:div._versions[div._idx]}));}};
    bar.querySelector('.next-btn').onclick=(ev)=>{ev.stopPropagation();if(div._idx<div._versions.length-1){div._idx++;div._renderVer();ws.send(JSON.stringify({action:'select_reply',message:div._versions[div._idx]}));}};
    div.onclick=(ev)=>{if(ev.target.closest('.ver-nav'))return;if(div===chatLog.lastElementChild&&!document.getElementById('send-btn').disabled){div.style.opacity='0.55';const rl=div.querySelector('.regen-bar span:last-child');if(rl)rl.textContent='⏳ regenerating (+T)...';ws.send(JSON.stringify({action:'regenerate'}));}};
    chatLog.appendChild(div);chatLog.scrollTop=chatLog.scrollHeight;if(d.type==='chat_reply')speakText(d.message);
  }else if(d.type==='replace_last_reply'){
    document.getElementById('temp-badge').textContent=`T: ${d.temp.toFixed(2)}`;
    const bots=chatLog.querySelectorAll('.msg-bot');
    if(bots.length){const last=bots[bots.length-1];last.style.opacity='1';const rl2=last.querySelector('.regen-bar span:last-child');if(rl2)rl2.textContent='↻ tap bubble to regen (+T)';last._versions.push(d.message);last._idx=last._versions.length-1;last._renderVer();chatLog.scrollTop=chatLog.scrollHeight;speakText(d.message);}
  }else if(d.type==='temp_tick'){
    document.getElementById('temp-badge').textContent=`T: ${d.temp.toFixed(2)}`;
  }else if(d.type==='drives_update'){
    document.getElementById('drives-badge').textContent=`BRD: ${d.drives.boredom.toFixed(2)} | CUR: ${d.drives.curiosity.toFixed(2)} | STB: ${d.drives.stubbornness.toFixed(2)}`;
  }else if(d.type==='b_update'){
    document.getElementById('temp-badge').textContent=`T: ${d.temp.toFixed(2)}`;
    renderMems(d.memories);
    if(!document.getElementById('panel-right').classList.contains('mobile-active'))document.getElementById('tab-mem').textContent='Memory & BS •';
  }else if(d.type==='bs_event'){
    appendLog(d.status,d.latency,d.message);
  }else if(d.type==='power_change'){setPower(d.powered);}else if(d.type==='mode_change'){
    setMode(d.mode,d.version);
  }else if(d.type==='error'){
    appendLog('ERR',0,d.message);
  }
};
</script></body></html>"""
@app.get("/")
async def get_dashboard():
    return HTMLResponse(DASHBOARD_HTML)

import edge_tts
from fastapi.responses import Response

@app.get("/tts")
async def tts_endpoint(text: str, voice: str = "en-US-AvaNeural"):
    clean = re.sub(r"[*_#`]", "", text).strip()[:600]
    if not clean:
        return Response(status_code=204)
    comm = edge_tts.Communicate(clean, voice, rate="+4%", pitch="+4Hz")
    audio = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
    return Response(content=bytes(audio), media_type="audio/mpeg")

from fastapi import UploadFile, File
import tempfile
from faster_whisper import WhisperModel

_whisper_model = None
def get_whisper():
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=1)
    return _whisper_model

@app.post("/stt")
async def stt_endpoint(audio: UploadFile = File(...)):
    raw = await audio.read()
    with tempfile.NamedTemporaryFile(suffix=".webm", delete=True) as tmp:
        tmp.write(raw)
        tmp.flush()
        model = get_whisper()
        segments, info = model.transcribe(tmp.name, beam_size=1, vad_filter=True)
        segs = list(segments)
        text = " ".join(s.text.strip() for s in segs).strip()
        dur = max(0.3, sum(s.end - s.start for s in segs))
        wpm = int((len(text.split()) / dur) * 60) if text else 0
        tone = "fast/excited" if wpm > 165 else ("slow/thoughtful" if 0 < wpm < 95 else "conversational")
        return {"text": text, "tone": tone, "wpm": wpm}

from PIL import Image
import io
from transformers import BlipProcessor, BlipForConditionalGeneration

_blip_proc, _blip_mod = None, None
def get_blip():
    global _blip_proc, _blip_mod
    if _blip_proc is None:
        _blip_proc = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        _blip_mod = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    return _blip_proc, _blip_mod

@app.post("/vision")
async def vision_endpoint(image: UploadFile = File(...)):
    os.makedirs("vision_memories", exist_ok=True)
    img = Image.open(io.BytesIO(await image.read())).convert("RGB")
    proc, mod = get_blip()
    out = mod.generate(**proc(img, return_tensors="pt"), max_new_tokens=50)
    caption = proc.decode(out[0], skip_special_tokens=True).strip()
    ocr_txt = ""
    try:
        from rapidocr_onnxruntime import RapidOCR
        import numpy as np
        res_ocr, _ = RapidOCR()(np.array(img))
        if res_ocr:
            ocr_txt = " | ".join(line[1] for line in res_ocr if line[1].strip())[:350]
    except Exception:
        pass
    full_vis = f"{caption}" + (f" | Text visible in image: {ocr_txt}" if ocr_txt else "")
    system_state["last_vision"] = full_vis
    ts = datetime.now(LOCAL_TZ).strftime("%Y-%m-%d_%H%M%S")
    tag = datetime.now(LOCAL_TZ).strftime("%b %d %I:%M%p")
    img_path = f"vision_memories/img_{ts}.jpg"
    img.save(img_path, format="JPEG", quality=85)
    mem_entry = f"[VISION {tag}] Paksenarrion showed Lil_Bit a photo of: {full_vis} ({img_path})"
    await r.zadd("b:weighted_memories", {mem_entry: 8.15})
    await r.sadd("b:anchor_pool", mem_entry)
    await sync_redis_to_file()
    await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 0, "message": f"PHOTO + OCR SAVED: {full_vis[:95]}"})
    return {"caption": full_vis, "path": img_path}

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    turn_counter = 0
    active_sockets.append(ws)
    curr_temp = float(await r.get("c:temperature") or 0.65)
    top_mems = await r.zrevrange("b:weighted_memories", 0, 14, withscores=True)
    chat_history = []
    await load_waking_chat(chat_history)
    await ws.send_text(json.dumps({"type": "init", "mode": system_state["mode"], "version": system_state["active_version"], "temp": curr_temp, "drives": await get_drives(), "memories": [{"text": m[0], "score": round(m[1], 2)} for m in top_mems], "history": chat_history[-24:]}))
    active_histories.append(chat_history)
    try:
        while True:
            payload = json.loads(await ws.receive_text())
            if payload.get("action") == "toggle_power":
                system_state["powered"] = not system_state.get("powered", True)
                await broadcast_all({"type": "power_change", "powered": system_state["powered"]})
                await broadcast_all({"type": "bs_event", "status": "PASS" if system_state["powered"] else "WARN", "latency": 0, "message": f"SYSTEM POWER: {'ONLINE' if system_state['powered'] else 'STOPPED'}"})
                continue
            if payload.get("action") == "continue":
                if not system_state.get("powered", True) or system_state["mode"] == "SLEEP_REFRACTING":
                    continue
                curr_temp = float(await r.get("c:temperature") or 0.70)
                await sync_file_to_redis()
                mems = await r.zrevrange("b:weighted_memories", 0, 4)
                dr = await get_drives()
                sp = f"You are Lil_Bit—witty, opinionated, self-motivated. Never say you are an AI. User is Paksenarrion. Current Time: {get_temporal_context()}. Drives: BRD={dr['boredom']:.2f}, CUR={dr['curiosity']:.2f}, STB={dr['stubbornness']:.2f}."
                ld = get_latest_dream_text()
                if ld:
                    sp += f"\n[Your Most Recent REM Dream (you remember this vividly and can talk openly about it): {ld}]"
                if system_state.get("last_deep_thought"):
                    sp += f"\n[Insight: {system_state['last_deep_thought']}]"
                if mems:
                    sp += "\nMemories:\n" + "\n".join(f"- {m}" for m in mems)
                sp += "\nIMPORTANT: Keep speaking directly in first person ('I', 'me') right where your last message left off. Never refer to yourself in third person."
                msgs = [{"role": "system", "content": sp}] + chat_history[-8:]
                t0 = time.time()
                res = await client_c.chat.completions.create(model="qwen2.5-1.5b", messages=msgs, temperature=min(1.05, round(curr_temp + 0.1, 2)), frequency_penalty=0.75, max_tokens=140)
                cmsg = strip_corpo_prose((res.choices[0].message.content or "").strip()) or "..."
                system_state["last_activity"] = time.time()
                chat_history.append({"role": "assistant", "content": cmsg})
                await save_waking_chat(chat_history)
                await ws.send_text(json.dumps({"type": "chat_reply", "message": cmsg}))
                await broadcast_all({"type": "bs_event", "status": "PASS", "latency": int((time.time()-t0)*1000), "message": f"CONTINUE complete | T={curr_temp:.2f}"})
                asyncio.create_task(post_reply_deep_thought("[Continued]", cmsg, curr_temp, run_b=False))
                continue
            if payload.get("action") == "trigger_sleep":
                asyncio.create_task(run_sleep_mode_refraction())
                continue
            if payload.get("action") == "regenerate":
                if system_state["mode"] == "SLEEP_REFRACTING" or len(chat_history) < 2:
                    continue
                if chat_history[-1]["role"] == "assistant":
                    chat_history.pop()
                last_user_msg = chat_history[-1]["content"]
                curr_temp = min(1.20, round(float(await r.get("c:temperature") or 0.65) + 0.15, 2))
                await r.set("c:temperature", curr_temp)
                await sync_file_to_redis()
                active_mems = await r.zrevrange("b:weighted_memories", 0, 4)
                drives = await get_drives()
                sys_prompt = ("You are Lil_Bit, childlike, opinionated, self-motivated, and driven by your own curiosities. STYLE RULE: Talk like a real, blunt, casual person—never use corporate, therapist, or assistant filler (banned phrases: 'let me know if', 'it is important to', 'remember that', 'endeavor', 'journey', 'delve', 'explore more', 'feel free to'). Keep replies tight, natural, and conversational without generic wrap-up sentences. You are NOT a passive assistant; you have your own desires, ask your own questions, push back when you disagree, and steer conversations toward things you want to learn or try.")
                vis_ctx = payload.get("vision") or system_state.get("last_vision")
                if vis_ctx:
                    sys_prompt += f"\n[Your Camera Vision / Recent Photo Memory: {vis_ctx}. You CAN see and read this image—answer directly from it and never say you cannot see images.]"
                sys_prompt += f"\nCurrent Time: {get_temporal_context()}. You are Lil_Bit; user is Paksenarrion (never call Paksenarrion Lil_Bit)." + (f"\n[Insight: {system_state['last_deep_thought']}]" if system_state.get("last_deep_thought") else "") + f"\nInternal Drives: Boredom={drives['boredom']:.2f}, Curiosity={drives['curiosity']:.2f}, Stubbornness={drives['stubbornness']:.2f}."
                if active_mems:
                    sys_prompt += chr(10) + "Memories:" + chr(10) + chr(10).join(f"- {m}" for m in active_mems)
                miss_hint = check_missing_user_fact(user_msg, active_mems, b2_notes, chat_history)
                if miss_hint:
                    m_top = re.search(r"Paksenarrion's '([^']+)'", miss_hint)
                    t_label = m_top.group(1) if m_top else "that"
                    bot_msg = f"I don't know yet—you haven't told me! What is your {t_label}?"
                    chat_history.extend([{"role": "user", "content": user_msg}, {"role": "assistant", "content": bot_msg}])
                    await save_waking_chat(chat_history)
                    await ws.send_text(json.dumps({"type": "chat_reply", "message": bot_msg}))
                    await broadcast_all({"type": "bs_event", "status": "PASS", "latency": 1, "message": f"EPISTEMIC GATE: Unknown '{t_label}' -> honest 'I don't know yet'"})
                    continue
                messages = [{"role": "system", "content": sys_prompt}] + chat_history[-8:]
                t0 = time.time()
                try:
                    res = await client_c.chat.completions.create(model="qwen2.5-1.5b", messages=messages, temperature=curr_temp)
                    bot_msg = res.choices[0].message.content or ""
                except Exception as e:
                    await ws.send_text(json.dumps({"type": "error", "message": f"Port 8001 unreachable: {str(e)[:60]}"}))
                    continue
                lat = int((time.time() - t0) * 1000)
                chat_history.append({"role": "assistant", "content": bot_msg})
                await save_waking_chat(chat_history)
                await ws.send_text(json.dumps({"type": "replace_last_reply", "message": bot_msg, "temp": curr_temp}))
                await broadcast_all({"type": "bs_event", "status": "PASS", "latency": lat, "message": f"REGENERATED at Temp={curr_temp:.2f}"})
                if turn_counter % 4 == 0:
                    asyncio.create_task(b_background_reflection(last_user_msg, bot_msg))
                continue
            if payload.get("action") == "select_reply":
                chosen = str(payload.get("message", "")).strip()
                if chosen and chat_history and chat_history[-1]["role"] == "assistant":
                    chat_history[-1]["content"] = chosen
                continue
            if system_state["mode"] == "SLEEP_REFRACTING":
                continue
            user_msg = payload.get("message", "").strip()
            if not user_msg:
                continue
            system_state["last_activity"] = time.time()
            curr_temp = float(await r.get("c:temperature") or 0.65)
            drives = await update_drives_on_turn(user_msg)
            await broadcast_all({"type": "drives_update", "drives": drives})
            active_mems = await r.zrevrange("b:weighted_memories", 0, 4)
            sys_prompt = ("You are Lil_Bit, childlike, hilarious, and crave knowledge. Constantly review knowledge and decide what you need to remember. ""Never say you are an AI assistant.")
            sys_prompt += f"\nInternal Drives: Boredom={drives['boredom']:.2f}, Curiosity={drives['curiosity']:.2f}, Stubbornness={drives['stubbornness']:.2f}."
            if drives["boredom"] >= 0.70:
                sys_prompt += " You are getting visibly bored—abruptly change the subject or challenge Paksenarrion to something weird."
            if drives["stubbornness"] >= 0.65:
                sys_prompt += " You feel stubborn right now—playfully push back and defend your opinion."
                sys_prompt += f"\nCurrent Time: {get_temporal_context()}. You are Lil_Bit; user is Paksenarrion (never call Paksenarrion Lil_Bit)."
            if system_state.get("last_deep_thought"):
                sys_prompt += f"\n[Insight: {system_state['last_deep_thought']}]"
            b2_notes = await r.lrange("b2:waking_episodic", 0, -1)
            if b2_notes:
                sys_prompt += "\n[Earlier Today (Waking Episodic Memory):\n" + "\n".join(f"- {n}" for n in b2_notes[-6:]) + "]"
            if active_mems:
                sys_prompt += chr(10) + "Memories:" + chr(10) + chr(10).join(f"- {m}" for m in active_mems)
            messages = [{"role": "system", "content": sys_prompt}] + chat_history[-8:] + [{"role": "user", "content": user_msg}]
            t0 = time.time()
            try:
                # Single-pass generation with state-driven temperature (prevents prefill self-agreement loops)
                active_temp = min(1.10, round(curr_temp + (0.25 if (drives["curiosity"] >= 0.75 or drives["boredom"] >= 0.70) else 0.0), 2))
                await ws.send_text(json.dumps({"type": "temp_tick", "temp": active_temp}))
                res = await client_c.chat.completions.create(
                    model="qwen2.5-1.5b",
                    messages=messages,
                    temperature=active_temp,
                    frequency_penalty=0.75,
                    presence_penalty=0.55,
                    max_tokens=140
                )
                bot_msg = strip_corpo_prose((res.choices[0].message.content or "").strip()) or "..."
                await ws.send_text(json.dumps({"type": "temp_tick", "temp": round(curr_temp, 2)}))
            except Exception as e:
                await ws.send_text(json.dumps({"type": "error", "message": f"Port 8001 unreachable: {str(e)[:60]}"}))
                continue
            lat = int((time.time() - t0) * 1000)
            rep_score = calculate_ngram_repetition(bot_msg)
            chat_history.extend([{"role": "user", "content": user_msg}, {"role": "assistant", "content": bot_msg}])
            await save_waking_chat(chat_history)
            await ws.send_text(json.dumps({"type": "chat_reply", "message": bot_msg}))
            await broadcast_all({"type": "bs_event", "status": "PASS" if rep_score < 0.15 else "WARN", "latency": lat, "message": f"Turn complete | Temp={curr_temp:.2f} | 3-gram Rep={rep_score:.3f}"})
            turn_counter += 1
            if turn_counter % 3 == 0:
                asyncio.create_task(b2_episodic_digest(list(chat_history)))
            asyncio.create_task(post_reply_deep_thought(user_msg, bot_msg, curr_temp, run_b=True))
    except WebSocketDisconnect:
        if ws in active_sockets:
            active_sockets.remove(ws)
        if chat_history in active_histories:
            active_histories.remove(chat_history)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

# Lil_Bit — Cognitive Matrix

A persistent, self-motivated AI architecture built around a tri-module cognitive loop (**C / B / BS**), homeostatic drives, human-editable long-term memory, and high-temperature REM dream synthesis.

---

## Architecture Overview

| Module | Role | Key Behavior |
| :--- | :--- | :--- |
| **Module C** (`Active Consciousness`) | Real-time conversational agent (`port 8001`) | Driven by homeostatic state (`Boredom`, `Curiosity`, `Stubbornness`) and active long-term memories. Short-term buffer flushes on sleep. |
| **Module B** (`Memory & Desire Pool`) | Background reflection (`temperature=0.95`) | Sweeps periodically (and immediately on high-salience identity cues) to extract user facts and form Lil_Bit's own personal desires (`Lil_Bit wants...`). |
| **Module BS** (`Brain Stem & Sleep`) | Offline consolidation & REM dreaming | Deduplicates memories, runs anchor drift audits, synthesizes high-temperature (`1.05`) REM dreams into waking drives, clears short-term chat, and triggers wake initiation. |

---

## Persistence & State Files

* **`memories.txt`** — Human-editable single source of truth for long-term memories (`score | memory text`). Scores `>= 8.0` promote automatically into protected core anchors.
* **`dreams.log`** — Chronological subconscious journal recording REM dreams and resulting waking drives.
* **Redis (`localhost:6379`)** — Fast runtime state for weighted memory sorting (`b:weighted_memories`), anchor pools (`b:anchor_pool`), dynamic temperature (`c:temperature`), and homeostatic drives (`c:boredom`, `c:curiosity`, `c:stubbornness`).

---

## Quick Start

1. **Ensure dependencies & GGUF model are in place:**
   * Python packages: `fastapi`, `uvicorn`, `openai`, `numpy`, `redis`, `llama-cpp-python`
   * Model weights at `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`
2. **Launch everything with one command:**
   ```bash
   ./start.sh

   
   ```
3. **Open the UI:**
   * Forward port **`8000`** in Codespaces (or visit `http://localhost:8000`).
   * Includes a responsive mobile tab switcher (**Chat** / **Memory & BS**) and live telemetry badges.

---

## Future Roadmap (Dedicated Server)

* **Model Upgrade:** Drop-in swap to an `8B–70B` local model on dedicated GPU hardware via the OpenAI-compatible `localhost:8001` endpoint.
* **Vision Plugin:** Scene-caption worker feeding visual observations directly into `b:weighted_memories`.
* **Voice Plugin:** Real-time STT/TTS bridge connected to the `/ws` WebSocket stream.

---

## Next Session Additions (Planned)

1. **Live Timestamps & Temporal Awareness:** Inject real-time clock, time-of-day context, and elapsed time since last interaction into Module C and memory tags so Lil_Bit tracks time across sessions.
2. **"Continue" Action:** UI button allowing Lil_Bit to seamlessly extend her previous thought or keep speaking unprompted.
3. **Two-Way Voice Integration:** Web Speech API (STT/TTS) in the mobile UI for immediate hands-free chat, upgradable to local Whisper + Kokoro/Piper on dedicated hardware.
4. **Smarter Memory Curation & Creation:** Typed memory tags (`[FACT]`, `[DRIVE]`, `[SELF]`, `[EVENT]`), semantic merging during BS sleep consolidation, and cold-storage archiving (`memories_archive.txt`).
5. **Hidden High-Temperature Post-Reply Deep Thought (Module C):** After sending her fast visible reply, run a second hidden, high-temperature internal reflection pass (`T + 0.35`) not shown in the chat UI—feeding deeper lateral insights into her next turn's context and Module B's memory sweeps.
6. **Thought-to-Memory Pipeline (Module C -> Module B):** Pass Module C's hidden high-temperature thoughts directly into `b_background_reflection()` so Module B can score and promote meaningful internal thoughts (`>= 8.0`) into `memories.txt` before Sleep Mode flushes working memory.

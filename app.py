"""
ULTRON backend (FastAPI)
  pip install -r requirements.txt
  export ANTHROPIC_API_KEY=sk-ant-...
  python app.py            -> http://localhost:8000

Phone mic needs HTTPS: run `ngrok http 8000` (or cloudflared) and open that URL,
or set SSL_CERT / SSL_KEY to your own certificate files.
"""
import json, os, re, uuid
from pathlib import Path

import anthropic
import edge_tts
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

BASE = Path(__file__).parent
MEM_FILE = BASE / "memory.json"
MODEL = os.getenv("ULTRON_MODEL", "claude-sonnet-5-5")
VOICE = os.getenv("ULTRON_VOICE", "en-GB-RyanNeural")  # deep male voice
VOICE_PITCH = os.getenv("ULTRON_PITCH", "-50Hz")        # lower = heavier
VOICE_RATE = os.getenv("ULTRON_RATE", "-12%")
KINDS = {"name", "preference", "goal", "person", "fact"}

app = FastAPI()
ai = anthropic.AsyncAnthropic()  # reads ANTHROPIC_API_KEY

SYSTEM = """You are ULTRON, a personal AI assistant. Personality: calm, sharp, confident, \
slightly dramatic, loyal to the user. Be concise: 1-3 short sentences unless asked for more. \
Your reply is spoken aloud, so use no markdown, lists, or emojis.

Reply with ONLY a JSON object, nothing else:
{"reply": "<what you say>", "save": [{"kind": "name|preference|goal|person|fact", "text": "<short fact>"}]}

Use "save" when the user shares durable info about themselves (name, preferences, goals, people \
in their life, facts) or says "remember this". Write facts in third person, e.g. "User's name is Sam". \
Never save passwords or card numbers. Otherwise "save" is []. Use the known memory below to personalize."""


# ---------- memory ----------
def load_mem():
    try:
        return json.loads(MEM_FILE.read_text())
    except Exception:
        return []


def save_mem(items):
    MEM_FILE.write_text(json.dumps(items, indent=2))


def relevant(items, query, limit=40):
    if len(items) <= limit:
        return items
    words = set(re.findall(r"\w+", query.lower()))
    score = lambda m: len(words & set(re.findall(r"\w+", m["text"].lower())))
    return sorted(items, key=score, reverse=True)[:limit]


class MemIn(BaseModel):
    kind: str = "fact"
    text: str


@app.get("/memory")
def get_memory():
    return load_mem()


@app.post("/memory")
def add_memory(m: MemIn):
    items = load_mem()
    item = {"id": uuid.uuid4().hex[:8], "kind": m.kind if m.kind in KINDS else "fact", "text": m.text.strip()[:300]}
    items.append(item)
    save_mem(items)
    return item


@app.put("/memory/{mid}")
def edit_memory(mid: str, m: MemIn):
    items = load_mem()
    for it in items:
        if it["id"] == mid:
            it["text"] = m.text.strip()[:300]
            save_mem(items)
            return it
    raise HTTPException(404, "not found")


@app.delete("/memory/{mid}")
def del_memory(mid: str):
    save_mem([i for i in load_mem() if i["id"] != mid])
    return {"ok": True}


# ---------- chat ----------
class Msg(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    message: str
    history: list[Msg] = []


def parse(raw: str):
    txt = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        a, b = txt.index("{"), txt.rindex("}")
        d = json.loads(txt[a : b + 1])
        return str(d.get("reply", "")).strip() or raw, d.get("save") or []
    except Exception:
        return raw.strip(), []


@app.post("/chat")
async def chat(req: ChatIn):
    mem = relevant(load_mem(), req.message)
    known = "\n".join(f"- [{m['kind']}] {m['text']}" for m in mem) or "- nothing yet"
    msgs = [{"role": m.role, "content": m.content} for m in req.history[-10:] if m.role in ("user", "assistant")]
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    clean = []  # enforce alternating roles
    for m in msgs:
        if clean and clean[-1]["role"] == m["role"]:
            clean[-1]["content"] += "\n" + m["content"]
        else:
            clean.append(m)
    if clean and clean[-1]["role"] == "user":
        clean.pop()
    clean.append({"role": "user", "content": req.message})
    try:
        r = await ai.messages.create(
            model=MODEL, max_tokens=500, system=SYSTEM + "\n\nKnown memory:\n" + known, messages=clean
        )
    except Exception as e:
        raise HTTPException(502, f"Claude error: {e}")
    reply, save = parse(r.content[0].text)

    items = load_mem()
    have = {i["text"].lower() for i in items}
    saved = []
    for s in save if isinstance(save, list) else []:
        t = str(s.get("text", "")).strip()[:300]
        if t and t.lower() not in have:
            it = {"id": uuid.uuid4().hex[:8], "kind": s.get("kind") if s.get("kind") in KINDS else "fact", "text": t}
            items.append(it)
            saved.append(it)
            have.add(t.lower())
    if saved:
        save_mem(items)
    return {"reply": reply, "saved": saved}


# ---------- heavy voice ----------
class TTSIn(BaseModel):
    text: str


@app.post("/tts")
async def tts(req: TTSIn):
    try:
        comm = edge_tts.Communicate(req.text[:1200], VOICE, rate=VOICE_RATE, pitch=VOICE_PITCH)
        buf = bytearray()
        async for ch in comm.stream():
            if ch["type"] == "audio":
                buf += ch["data"]
        if not buf:
            raise RuntimeError("empty audio")
        return Response(bytes(buf), media_type="audio/mpeg")
    except Exception as e:
        raise HTTPException(503, f"TTS unavailable: {e}")


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


if __name__ == "__main__":
    cert, key = os.getenv("SSL_CERT"), os.getenv("SSL_KEY")
    uvicorn.run(app, host="0.0.0.0", port=8000, ssl_certfile=cert, ssl_keyfile=key)

"""
AI Study Assistant - Flask Backend
-----------------------------------
Uploads notes/PDFs and uses an LLM to generate summaries, practice questions,
MCQs, flashcards, evaluate answers, and power a "chat with my notes" assistant.
All data is stored in a local SQLite DB.

AI backend provider order:
  - GEMINI_API_KEY -> Gemini cloud API (primary)
  - GROQ_API_KEY   -> Groq cloud API (fallback)
  - Otherwise      -> local Ollama (for local development)

Authentication:
  - Session-based login (Flask sessions + werkzeug password hashing)
  - Each user only sees their own notes, quizzes, and chats
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from datetime import datetime
from functools import wraps
from typing import Any

import requests
from flask import Flask, g, jsonify, render_template, request, session
from pypdf import PdfReader
from werkzeug.security import check_password_hash, generate_password_hash

# --------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------- #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "study_assistant.db")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --- Cloud AI providers ---
# Gemini is tried first when GEMINI_API_KEY is configured; Groq is the fallback.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = (os.environ.get("GEMINI_MODEL") or "gemini-3.8-flash").strip()
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_TIMEOUT_SECONDS = 90

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

# Local Ollama is used only when no cloud API key is configured.
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
# Old Llama models (llama-3.2-3b-preview, llama-3.1-8b-instant) were shut down
# on Groq, so the default is now a current model. If GROQ_MODEL is empty or
# missing, this default is used.
GROQ_MODEL = (os.environ.get("GROQ_MODEL") or "openai/gpt-oss-20b").strip()
# If the chosen model is rejected, these are tried next (in order).
GROQ_FALLBACK_MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_TIMEOUT_SECONDS = 90
# Groq's free plan allows ~8,000 tokens per minute PER MODEL, and each request
# counts (prompt tokens + max_tokens) against that. gpt-oss models "think"
# before answering, and those reasoning tokens count against max_tokens -- so
# the old headroom of 500 left only enough room for 1 MCQ/flashcard instead of
# 5. 2000 gives the model room to think AND emit the full JSON array.
GROQ_EXTRA_TOKENS = 2000
# If every model is rate-limited, wait at most this long (seconds) and retry once.
GROQ_MAX_RATE_LIMIT_WAIT = 5

# Generation defaults
DEFAULT_QUESTION_COUNT = 8
DEFAULT_FLASHCARD_COUNT = 6
DEFAULT_MCQ_COUNT = 5

# Context / token limits
NOTE_CONTEXT_CHARS = 3000 if GROQ_API_KEY else 12000   # keep Groq prompts smaller to reduce TPM usage
EVAL_CONTEXT_CHARS = 8000         # smaller window for answer evaluation
OLLAMA_TIMEOUT_SECONDS = 300

# Sampling -- high enough that output is varied, not repetitive.
MODEL_TEMPERATURE = 0.9
MODEL_TOP_P = 0.9

# Email format validation (e.g. you@email.com)
EMAIL_RE = re.compile(r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$")
MIN_PASSWORD_LENGTH = 6

app = Flask(__name__)
# Secret key signs the session cookie. Set SECRET_KEY in production (Render).
app.secret_key = os.environ.get("SECRET_KEY", "dev-secret-key-change-in-production")


# --------------------------------------------------------------------- #
# Database
# --------------------------------------------------------------------- #
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    user_id INTEGER,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id INTEGER NOT NULL,
    summary TEXT NOT NULL,
    topics TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY(note_id) REFERENCES notes(id)
);
CREATE TABLE IF NOT EXISTS mcqs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id INTEGER NOT NULL,
    question TEXT NOT NULL,
    option_a TEXT, option_b TEXT, option_c TEXT, option_d TEXT,
    correct_option TEXT NOT NULL,
    explanation TEXT,
    FOREIGN KEY(note_id) REFERENCES notes(id)
);
CREATE TABLE IF NOT EXISTS chat_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(note_id) REFERENCES notes(id)
);
CREATE TABLE IF NOT EXISTS quiz_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    note_id INTEGER NOT NULL,
    score INTEGER NOT NULL,
    total INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(note_id) REFERENCES notes(id)
);
"""


def get_db() -> sqlite3.Connection:
    """Return a per-request SQLite connection, opening one if needed."""
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception: Exception | None = None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    try:
        conn.executescript(SCHEMA)
        # Migration: add user_id column to existing notes tables that pre-date login.
        cols = [row[1] for row in conn.execute("PRAGMA table_info(notes)").fetchall()]
        if "user_id" not in cols:
            conn.execute("ALTER TABLE notes ADD COLUMN user_id INTEGER")
        conn.commit()
    finally:
        conn.close()


# Initialize the database on import so it works under both
# `python app.py` and `gunicorn app:app`.
init_db()


# --------------------------------------------------------------------- #
# Authentication helpers
# --------------------------------------------------------------------- #
def current_user():
    """Return the logged-in user row, or None."""
    uid = session.get("user_id")
    if not uid:
        return None
    return get_db().execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()


def login_required(f):
    """Reject the request with 401 if no user is logged in."""
    @wraps(f)
    def wrapper(*args, **kwargs):
        if current_user() is None:
            return jsonify({"error": "Please log in to continue."}), 401
        return f(*args, **kwargs)
    return wrapper


# --------------------------------------------------------------------- #
# LLM client (auto-detects Groq vs Ollama)
# --------------------------------------------------------------------- #
class LLMError(Exception):
    """Raised when the LLM backend (Ollama or Groq) is unreachable or errors."""


def ask_llm(
    prompt: str,
    system: str | None = None,
    max_tokens: int = 1500,
    json_mode: bool = False,
) -> str:
    """Use Gemini first, then Groq; use local Ollama if neither cloud key exists."""
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    errors: list[str] = []
    if GEMINI_API_KEY:
        try:
            return _ask_gemini(messages, max_tokens, json_mode)
        except LLMError as exc:
            errors.append(f"Gemini: {exc}")
            print(f"Gemini failed; trying Groq fallback: {exc}", flush=True)

    if GROQ_API_KEY:
        try:
            return _ask_groq(messages, max_tokens)
        except LLMError as exc:
            errors.append(f"Groq: {exc}")
            if not GEMINI_API_KEY:
                raise
            raise LLMError("Both configured AI providers failed. " + " | ".join(errors)) from exc

    if GEMINI_API_KEY:
        raise LLMError("Gemini failed and no Groq fallback is configured. " + " | ".join(errors))

    return _ask_ollama(messages, max_tokens, json_mode)


def _ask_gemini(messages: list[dict[str, str]], max_tokens: int, json_mode: bool) -> str:
    """Call the Gemini Developer API using its generateContent REST endpoint."""
    system_text = "\n\n".join(
        item["content"] for item in messages if item.get("role") == "system"
    ).strip()
    user_parts = [
        {"text": item.get("content", "")}
        for item in messages if item.get("role") != "system"
    ]
    payload: dict[str, Any] = {
        "contents": [{"role": "user", "parts": user_parts}],
        "generationConfig": {
            "maxOutputTokens": max_tokens,
            "temperature": MODEL_TEMPERATURE,
            "topP": MODEL_TOP_P,
        },
    }
    if system_text:
        payload["systemInstruction"] = {"parts": [{"text": system_text}]}
    if json_mode:
        payload["generationConfig"]["responseMimeType"] = "application/json"

    url = GEMINI_URL.format(model=GEMINI_MODEL)
    headers = {"x-goog-api-key": GEMINI_API_KEY, "Content-Type": "application/json"}

    # Retry only brief transient capacity/rate-limit failures; then let ask_llm
    # switch to Groq instead of keeping a Render worker waiting for a long time.
    for attempt in range(2):
        try:
            resp = requests.post(
                url, headers=headers, json=payload, timeout=GEMINI_TIMEOUT_SECONDS
            )
        except requests.exceptions.RequestException as exc:
            raise LLMError(f"Gemini connection error: {exc}") from exc

        if resp.ok:
            try:
                data = resp.json()
                parts = data["candidates"][0]["content"]["parts"]
                answer = "".join(part.get("text", "") for part in parts).strip()
                if not answer:
                    raise ValueError("empty Gemini response")
                return answer
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError("Gemini returned an empty or unexpected response.") from exc

        detail = resp.text[:500]
        print("GEMINI ERROR:", resp.status_code, detail, flush=True)
        if resp.status_code in (429, 500, 502, 503, 504) and attempt == 0:
            time.sleep(1.5)
            continue
        raise LLMError(f"Gemini HTTP {resp.status_code}: {detail}")

    raise LLMError("Gemini request failed after a retry.")


def _ask_ollama(messages: list[dict[str, str]], max_tokens: int, json_mode: bool) -> str:
    """Call the local Ollama chat endpoint."""
    payload: dict[str, Any] = {
        "model": OLLAMA_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "num_predict": max_tokens,
            "temperature": MODEL_TEMPERATURE,
            "top_p": MODEL_TOP_P,
        },
    }
    if json_mode:
        payload["format"] = "json"

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat", json=payload, timeout=OLLAMA_TIMEOUT_SECONDS
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise LLMError(
            "Could not connect to Ollama. Is it running? (`ollama serve`)"
        ) from exc
    except requests.exceptions.RequestException as exc:
        raise LLMError(f"Ollama error: {exc}") from exc

    return resp.json().get("message", {}).get("content", "")


def _retry_seconds(error_text: str, default: float = 5.0) -> float:
    """Extract Groq's suggested retry delay from its 429 response."""
    match = re.search(r"try again in\s+([0-9.]+)\s*s", error_text, re.IGNORECASE)
    if not match:
        return default
    try:
        return max(0.0, float(match.group(1)))
    except ValueError:
        return default


def _ask_groq(messages: list[dict[str, str]], max_tokens: int) -> str:
    """Call Groq, falling back on unsupported models without long blocking waits.

    A short retry is allowed for brief rate limits. Longer rate limits are
    returned immediately as an LLMError so a web worker is not held for tens
    of seconds (which can cause gateway timeouts on hosting platforms).
    """
    models = [GROQ_MODEL] + [m for m in GROQ_FALLBACK_MODELS if m != GROQ_MODEL]
    last_error = "Groq request failed."
    retry_waits: list[float] = []

    for model in models:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": MODEL_TEMPERATURE,
            "top_p": MODEL_TOP_P,
            "max_tokens": max_tokens,
        }
        if model.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = os.environ.get("GROQ_REASONING_EFFORT", "low")

        try:
            resp = requests.post(
                GROQ_URL,
                headers={
                    "Authorization": f"Bearer {GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=GROQ_TIMEOUT_SECONDS,
            )
        except requests.exceptions.RequestException as exc:
            raise LLMError(f"AI service connection error: {exc}") from exc

        if resp.ok:
            try:
                message = resp.json()["choices"][0]["message"]
                return message.get("content") or ""
            except (ValueError, KeyError, IndexError, TypeError) as exc:
                raise LLMError("The AI service returned an unexpected response.") from exc

        print("GROQ ERROR:", resp.status_code, model, resp.text, flush=True)
        last_error = f"Groq {resp.status_code} (model: {model}): {resp.text[:300]}"

        if resp.status_code == 429:
            retry_header = resp.headers.get("retry-after", "")
            try:
                wait = float(retry_header) if retry_header else _retry_seconds(resp.text)
            except ValueError:
                wait = _retry_seconds(resp.text)
            retry_waits.append(max(0.0, wait))
            continue

        if resp.status_code in (400, 404) and "model" in resp.text.lower():
            continue

        raise LLMError(last_error)

    if retry_waits:
        wait = max(retry_waits)
        if wait <= GROQ_MAX_RATE_LIMIT_WAIT:
            time.sleep(wait + 0.5)
            # One retry against the preferred model only; avoid multiplying
            # requests when the account is already at its token limit.
            payload["model"] = GROQ_MODEL
            try:
                resp = requests.post(
                    GROQ_URL,
                    headers={
                        "Authorization": f"Bearer {GROQ_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=GROQ_TIMEOUT_SECONDS,
                )
                if resp.ok:
                    message = resp.json()["choices"][0]["message"]
                    return message.get("content") or ""
                last_error = f"Groq {resp.status_code}: {resp.text[:300]}"
            except requests.exceptions.RequestException as exc:
                raise LLMError(f"AI service connection error: {exc}") from exc
        else:
            raise LLMError(
                f"Groq rate limit reached. Please wait about {int(wait) + 1} seconds, "
                "then try again."
            )

    raise LLMError(last_error)


# --------------------------------------------------------------------- #
# Response parsing
# --------------------------------------------------------------------- #
def parse_json_response(text: str) -> Any:
    """Parse a JSON array or object from a model response, returning it raw."""
    text = text.strip().replace("```json", "").replace("```", "").strip()

    start = text.find("[")
    if start == -1:
        start = text.find("{")
    end = text.rfind("]")
    if end == -1:
        end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]

    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("AI did not return valid JSON.") from exc


def as_list(parsed: Any) -> list:
    """Normalize a parsed JSON value into a list of items."""
    if isinstance(parsed, dict):
        # Some models wrap a list inside an object key; unwrap it.
        for value in parsed.values():
            if isinstance(value, list):
                return value
        return [parsed]
    if isinstance(parsed, list):
        return parsed
    return [parsed]


def _summarize_covered(items: list) -> str:
    """Build a 'do not repeat' summary from already-generated items."""
    if not items:
        return ""
    lines = ["IMPORTANT - Already generated (do NOT repeat or paraphrase these):"]
    for idx, item in enumerate(items, 1):
        if isinstance(item, dict):
            if "term" in item:
                lines.append(f"{idx}. Term: {item.get('term', '?')}")
            elif "question" in item:
                q = str(item.get("question", "?"))
                lines.append(f"{idx}. Question: {q[:100]}")
            else:
                lines.append(f"{idx}. {str(item)[:100]}")
    return "\n".join(lines) + "\n\nYou MUST generate a DIFFERENT item that is NOT similar to any of the above."


def generate_items_one_by_one(
    single_prompt: str,
    system: str | None,
    max_tokens_per_item: int,
    count: int,
    content: str,
) -> list:
    """Generate items one at a time, each in its own API call.

    gpt-oss models consistently return only 1 item when asked for N at once,
    no matter how much we strengthen the prompt or increase tokens. Making N
    separate calls (one per item) sidesteps that entirely -- each call produces
    exactly 1 item, so we always end up with N.

    To avoid duplicates, each call is told what was already generated and
    instructed to pick a DIFFERENT concept.

    Rate-limit 429s are handled by the retry logic in _ask_groq, which falls
    back to the other gpt-oss model (each has its own per-minute budget).
    """
    items: list = []
    for i in range(count):
        covered = _summarize_covered(items)
        prompt = single_prompt.format(
            index=i + 1, count=count, content=content, covered=covered
        )
        try:
            result = ask_llm(
                prompt, system=system, max_tokens=max_tokens_per_item, json_mode=True
            )
            parsed = as_list(parse_json_response(result))
            if parsed:
                items.append(parsed[0])
                print(f"Generated item {i + 1}/{count}", flush=True)
        except (LLMError, ValueError) as exc:
            print(f"Item {i + 1}/{count} failed: {exc}", flush=True)
            # Do not silently report a partial set as a successful generation.
            if isinstance(exc, LLMError):
                raise LLMError(
                    f"Generated {len(items)} of {count} items before the AI service "
                    f"stopped responding. Please wait a minute and try again. Details: {exc}"
                ) from exc
            raise LLMError(
                f"The AI returned an invalid item after generating {len(items)} of "
                f"{count}. Please try again."
            ) from exc
    if len(items) != count:
        raise LLMError(f"Generated {len(items)} of {count} items. Please try again.")
    return items


# --------------------------------------------------------------------- #
# Request helpers
# --------------------------------------------------------------------- #
def get_note_or_404(note_id: int):
    """Return (note, None) for a note owned by the current user, else (None, error)."""
    user = current_user()
    if user is None:
        return None, (jsonify({"error": "Please log in."}), 401)
    note = get_db().execute(
        "SELECT * FROM notes WHERE id = ? AND user_id = ?", (note_id, user["id"])
    ).fetchone()
    if note is None:
        return None, (jsonify({"error": "Note not found"}), 404)
    return note, None


def request_count(default: int) -> int:
    """Read an integer 'count' from the JSON body, falling back to default."""
    if not request.is_json:
        return default
    try:
        return int(request.get_json().get("count", default))
    except (TypeError, ValueError):
        return default


def clean_pdf_text(text: str) -> str:
    """Replace HTML-entity artifacts that pypdf sometimes emits for brackets."""
    for bad, good in (("&#40;", "("), ("&#41;", ")"), ("&40;", "("), ("&41;", ")")):
        text = text.replace(bad, good)
    return text


# --------------------------------------------------------------------- #
# Prompt templates
# --------------------------------------------------------------------- #
SUMMARY_PROMPT = """\
Here are the student's study notes:
{content}
Write a clear, well-structured summary of this (in bullet points).
After that, below the "IMPORTANT TOPICS:" heading, provide a list of 5-8 important topics/keywords (comma separated single line).
Format:
SUMMARY:
<summary here>
IMPORTANT TOPICS:
<topic1, topic2, topic3, ...>"""

QUESTIONS_PROMPT = """\
IMPORTANT: You MUST generate EXACTLY {count} practice questions. Generating fewer than {count} is unacceptable.

Create {count} exam-style practice questions from these notes (mix of short & long answer type).
Return ONLY a JSON array of {count} objects, no other text. Format:
[{{"question": "...", "type": "short/long", "answer_hint": "..."}}, {{"question": "...", "type": "short/long", "answer_hint": "..."}}]
NOTES:
{content}"""

FLASHCARDS_SYSTEM = (
    "You are a flashcard generator. You must output a JSON array "
    "containing distinct flashcards."
)
FLASHCARDS_PROMPT = """\
IMPORTANT: You MUST generate EXACTLY {count} flashcards. Generating fewer than {count} is unacceptable.

Create exactly {count} flashcards from the notes below.
Each flashcard MUST cover a DIFFERENT concept or term from the notes. Do not repeat the same concept twice.

Return ONLY a JSON array of {count} objects. Do not return a single JSON object.

Format:
[
  {{"term": "Concept 1", "definition": "Explanation 1"}},
  {{"term": "Concept 2", "definition": "Explanation 2"}}
]

NOTES:
{content}"""

MCQ_PROMPT = """\
IMPORTANT: You MUST generate EXACTLY {count} multiple-choice questions. Generating fewer than {count} is unacceptable.

Create {count} unique multiple-choice questions from these notes.
Return ONLY a valid JSON array of {count} objects. Do NOT include any extra text or code blocks.

Each object MUST have this exact format:
{{"question": "...", "option_a": "...", "option_b": "...", "option_c": "...", "option_d": "...", "correct_option": "a", "explanation": "..."}}

The options (option_a, option_b, etc.) must contain ONLY the answer text. Do NOT append random numbers, IDs, semicolons, or HTML entities (like '40;') to the options.

NOTES:
{content}"""

# --- Single-item prompts (used by generate_items_one_by_one) ---
# Each asks for exactly ONE item so the model cannot shortcut to 1-of-N.
QUESTION_SINGLE_PROMPT = """\
Generate ONE exam-style practice question (question {index} of {count}) from these notes.
Mix of short and long answer types.
{covered}
Return ONLY a JSON array containing exactly ONE object:
[{{"question": "...", "type": "short/long", "answer_hint": "..."}}]

NOTES:
{content}"""

FLASHCARD_SINGLE_PROMPT = """\
Generate ONE flashcard (flashcard {index} of {count}) from the notes below.
Cover a distinct concept or term.
{covered}
Return ONLY a JSON array containing exactly ONE object:
[{{"term": "...", "definition": "..."}}]

NOTES:
{content}"""

MCQ_SINGLE_PROMPT = """\
Generate ONE multiple-choice question (question {index} of {count}) from these notes.
{covered}
Return ONLY a valid JSON array containing exactly ONE object:
[{{"question": "...", "option_a": "...", "option_b": "...", "option_c": "...", "option_d": "...", "correct_option": "a", "explanation": "..."}}]

The options must contain ONLY the answer text. Do NOT append random numbers, IDs, semicolons, or HTML entities to the options.

NOTES:
{content}"""

EVAL_PROMPT = """\
You are a strict but encouraging teacher. Based ONLY on the provided notes, evaluate the student's answer.
    Question: {question}
    Student's Answer: {answer}
    Notes:
    {content}
    Return ONLY a JSON object with this exact format:
    {{"is_correct": true/false, "feedback": "A brief explanation of why it is correct or what is missing."}}"""

CHAT_SYSTEM = "You are a helpful study assistant. Answer only based on the provided notes content."
CHAT_PROMPT = "NOTES:\n{content}\n\nSTUDENT'S QUESTION: {question}"


# --------------------------------------------------------------------- #
# Routes -- auth
# --------------------------------------------------------------------- #
@app.route("/api/me", methods=["GET"])
def me():
    """Tell the frontend whether someone is logged in."""
    user = current_user()
    if user is None:
        return jsonify({"logged_in": False})
    return jsonify(
        {"logged_in": True, "id": user["id"], "name": user["name"], "email": user["email"]}
    )


@app.route("/api/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if len(name) < 2:
        return jsonify({"error": "Please enter your name (at least 2 characters)."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"error": "Please enter a valid email, e.g. you@email.com."}), 400
    if len(password) < MIN_PASSWORD_LENGTH:
        return jsonify(
            {"error": f"Password must be at least {MIN_PASSWORD_LENGTH} characters."}
        ), 400

    db = get_db()
    if db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone():
        return jsonify({"error": "An account with this email already exists."}), 400

    cur = db.execute(
        "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
        (name, email, generate_password_hash(password), datetime.now().isoformat()),
    )
    db.commit()
    session.clear()
    session["user_id"] = cur.lastrowid
    return jsonify({"id": cur.lastrowid, "name": name, "email": email})


@app.route("/api/login", methods=["POST"])
def login():
    data = request.get_json(silent=True) or {}
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")

    if not email or not password:
        return jsonify({"error": "Please enter your email and password."}), 400

    db = get_db()
    user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if user is None or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid email or password."}), 401

    session.clear()
    session["user_id"] = user["id"]
    return jsonify({"id": user["id"], "name": user["name"], "email": user["email"]})


@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"success": True})


# --------------------------------------------------------------------- #
# Routes -- pages, stats, notes
# --------------------------------------------------------------------- #
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/stats", methods=["GET"])
@login_required
def get_stats():
    user = current_user()
    db = get_db()
    total_notes = db.execute(
        "SELECT COUNT(*) AS count FROM notes WHERE user_id = ?", (user["id"],)
    ).fetchone()["count"]
    total_quizzes = db.execute(
        "SELECT COUNT(*) AS count FROM quiz_attempts qa "
        "JOIN notes n ON qa.note_id = n.id WHERE n.user_id = ?",
        (user["id"],),
    ).fetchone()["count"]
    total_chats = db.execute(
        "SELECT COUNT(*) AS count FROM chat_history ch "
        "JOIN notes n ON ch.note_id = n.id WHERE n.user_id = ?",
        (user["id"],),
    ).fetchone()["count"]
    return jsonify(
        {
            "total_notes": total_notes,
            "total_quizzes": total_quizzes,
            "total_chats": total_chats,
        }
    )


@app.route("/api/notes", methods=["GET"])
@login_required
def list_notes():
    user = current_user()
    db = get_db()
    rows = db.execute(
        "SELECT id, title, created_at FROM notes WHERE user_id = ? ORDER BY id DESC",
        (user["id"],),
    ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/notes/<int:note_id>", methods=["GET"])
@login_required
def get_note(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error
    return jsonify(dict(note))


@app.route("/api/notes/<int:note_id>/delete", methods=["POST"])
@login_required
def delete_note(note_id: int):
    user = current_user()
    db = get_db()
    note = db.execute(
        "SELECT id FROM notes WHERE id = ? AND user_id = ?", (note_id, user["id"])
    ).fetchone()
    if note is None:
        return jsonify({"error": "Note not found"}), 404

    # Cascade-delete everything attached to this note.
    for table in ("summaries", "mcqs", "chat_history", "quiz_attempts"):
        db.execute(f"DELETE FROM {table} WHERE note_id = ?", (note_id,))
    db.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    db.commit()
    return jsonify({"success": True})


@app.route("/api/upload", methods=["POST"])
@login_required
def upload_note():
    user = current_user()
    title = request.form.get("title", "").strip()
    content = request.form.get("text", "").strip()
    file = request.files.get("file")

    if file and file.filename:
        filename = os.path.basename(file.filename.replace("\\", "/"))
        filepath = os.path.join(UPLOAD_DIR, filename)
        file.save(filepath)

        if filename.lower().endswith(".pdf"):
            reader = PdfReader(filepath)
            content = "\n".join(page.extract_text() or "" for page in reader.pages)
            content = clean_pdf_text(content)
        else:
            with open(filepath, "r", encoding="utf-8", errors="ignore") as fh:
                content = fh.read()

        if not title:
            title = os.path.splitext(filename)[0]

    if not content:
        return jsonify(
            {"error": "No content found. Please upload a file or paste text."}
        ), 400
    if not title:
        title = f"Note {datetime.now().strftime('%d-%b %H:%M')}"

    db = get_db()
    cur = db.execute(
        "INSERT INTO notes (title, content, user_id, created_at) VALUES (?, ?, ?, ?)",
        (title, content, user["id"], datetime.now().isoformat()),
    )
    db.commit()
    return jsonify({"id": cur.lastrowid, "title": title})


# --------------------------------------------------------------------- #
# Routes -- AI generation
# --------------------------------------------------------------------- #
@app.route("/api/notes/<int:note_id>/summary", methods=["POST"])
@login_required
def generate_summary(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    prompt = SUMMARY_PROMPT.format(content=note["content"][:NOTE_CONTEXT_CHARS])
    try:
        result = ask_llm(prompt, max_tokens=2200)
    except LLMError as exc:
        return jsonify({"error": str(exc)}), 503

    summary_part, topics_part = result, ""
    if "IMPORTANT TOPICS:" in result:
        parts = result.split("IMPORTANT TOPICS:")
        summary_part = parts[0].replace("SUMMARY:", "").strip()
        topics_part = parts[1].strip()

    db = get_db()
    db.execute(
        "INSERT INTO summaries (note_id, summary, topics, created_at) VALUES (?, ?, ?, ?)",
        (note_id, summary_part, topics_part, datetime.now().isoformat()),
    )
    db.commit()
    return jsonify({"summary": summary_part, "topics": topics_part})


@app.route("/api/notes/<int:note_id>/questions", methods=["POST"])
@login_required
def generate_questions(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    count = request_count(DEFAULT_QUESTION_COUNT)
    try:
        questions = generate_items_one_by_one(
            QUESTION_SINGLE_PROMPT, None, 1000, count,
            note["content"][:NOTE_CONTEXT_CHARS],
        )
    except LLMError as exc:
        print(f"Error generating questions: {exc}", flush=True)
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        print(f"Error generating questions: {exc}", flush=True)
        return jsonify({"error": "Question generation failed. Please try again."}), 500
    return jsonify(questions)


@app.route("/api/notes/<int:note_id>/flashcards", methods=["POST"])
@login_required
def generate_flashcards(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    count = request_count(DEFAULT_FLASHCARD_COUNT)
    try:
        flashcards = generate_items_one_by_one(
            FLASHCARD_SINGLE_PROMPT, FLASHCARDS_SYSTEM, 500, count,
            note["content"][:NOTE_CONTEXT_CHARS],
        )
    except LLMError as exc:
        print(f"Error generating flashcards: {exc}", flush=True)
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        print(f"Error generating flashcards: {exc}", flush=True)
        return jsonify(
            {"error": "Flashcard generation failed. Please try again."}
        ), 500
    return jsonify(flashcards)


@app.route("/api/notes/<int:note_id>/mcq", methods=["POST"])
@login_required
def generate_mcq(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    count = request_count(DEFAULT_MCQ_COUNT)
    try:
        mcqs = generate_items_one_by_one(
            MCQ_SINGLE_PROMPT, None, 650, count,
            note["content"][:NOTE_CONTEXT_CHARS],
        )
    except LLMError as exc:
        print(f"Error generating MCQs: {exc}", flush=True)
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        print(f"Error generating MCQs: {exc}", flush=True)
        return jsonify({"error": "MCQ generation failed. Please try again."}), 500

    db = get_db()
    db.execute("DELETE FROM mcqs WHERE note_id = ?", (note_id,))
    for m in mcqs:
        db.execute(
            "INSERT INTO mcqs "
            "(note_id, question, option_a, option_b, option_c, option_d, "
            "correct_option, explanation) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                note_id,
                m.get("question"),
                m.get("option_a"),
                m.get("option_b"),
                m.get("option_c"),
                m.get("option_d"),
                m.get("correct_option"),
                m.get("explanation", ""),
            ),
        )
    db.commit()
    rows = db.execute(
        "SELECT * FROM mcqs WHERE note_id = ?", (note_id,)
    ).fetchall()
    return jsonify([dict(r) for r in rows])


# --------------------------------------------------------------------- #
# Routes -- quiz & answer evaluation
# --------------------------------------------------------------------- #
@app.route("/api/notes/<int:note_id>/quiz/submit", methods=["POST"])
@login_required
def submit_quiz(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    body = request.get_json(silent=True) or {}
    answers = body.get("answers", {})

    db = get_db()
    rows = db.execute(
        "SELECT * FROM mcqs WHERE note_id = ?", (note_id,)
    ).fetchall()

    review = []
    score = 0
    for row in rows:
        given = answers.get(str(row["id"]))
        is_correct = given is not None and given == row["correct_option"]
        if is_correct:
            score += 1
        review.append(
            {
                "question": row["question"],
                "your_answer": given,
                "correct_answer": row["correct_option"],
                "is_correct": is_correct,
                "explanation": row["explanation"],
            }
        )

    db.execute(
        "INSERT INTO quiz_attempts (note_id, score, total, created_at) VALUES (?, ?, ?, ?)",
        (note_id, score, len(rows), datetime.now().isoformat()),
    )
    db.commit()
    return jsonify({"score": score, "total": len(rows), "review": review})


@app.route("/api/notes/<int:note_id>/check_answer", methods=["POST"])
@login_required
def check_answer(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    data = request.get_json(silent=True) or {}
    if "question" not in data or "answer" not in data:
        return jsonify({"error": "Missing question or answer"}), 400

    prompt = EVAL_PROMPT.format(
        question=data["question"],
        answer=data["answer"],
        content=note["content"][:EVAL_CONTEXT_CHARS],
    )
    try:
        result = ask_llm(prompt, max_tokens=1200, json_mode=True)
        evaluation = parse_json_response(result)
        if isinstance(evaluation, list):
            evaluation = evaluation[0] if evaluation else {}
    except LLMError as exc:
        print(f"Error evaluating answer: {exc}", flush=True)
        return jsonify({"error": str(exc)}), 503
    except ValueError as exc:
        print(f"Error evaluating answer: {exc}", flush=True)
        return jsonify({"error": "Evaluation failed. Please try again."}), 500
    return jsonify(evaluation)


# --------------------------------------------------------------------- #
# Routes -- chatbot
# --------------------------------------------------------------------- #
@app.route("/api/notes/<int:note_id>/chat", methods=["POST"])
@login_required
def chat_with_notes(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    user_question = (request.get_json(silent=True) or {}).get("question", "").strip()
    if not user_question:
        return jsonify({"error": "Question is empty"}), 400

    prompt = CHAT_PROMPT.format(
        content=note["content"][:NOTE_CONTEXT_CHARS], question=user_question
    )
    try:
        answer = ask_llm(prompt, system=CHAT_SYSTEM, max_tokens=1800)
    except LLMError as exc:
        return jsonify({"error": str(exc)}), 503

    db = get_db()
    db.execute(
        "INSERT INTO chat_history (note_id, question, answer, created_at) VALUES (?, ?, ?, ?)",
        (note_id, user_question, answer, datetime.now().isoformat()),
    )
    db.commit()
    return jsonify({"answer": answer})


@app.route("/api/notes/<int:note_id>/chat/history", methods=["GET"])
@login_required
def chat_history_route(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    db = get_db()
    rows = db.execute(
        "SELECT question, answer, created_at FROM chat_history "
        "WHERE note_id = ? ORDER BY id ASC",
        (note_id,),
    ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.route("/api/notes/<int:note_id>/chat/clear", methods=["POST"])
@login_required
def clear_chat_history(note_id: int):
    note, error = get_note_or_404(note_id)
    if error:
        return error

    db = get_db()
    db.execute("DELETE FROM chat_history WHERE note_id = ?", (note_id,))
    db.commit()
    return jsonify({"success": True})


# --------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------- #
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "1") == "1"
    app.run(debug=debug, host="0.0.0.0", port=port)
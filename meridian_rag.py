"""
Meridian - a retrieval-augmented question answering workspace (single file).

Run
    pip install streamlit numpy requests scikit-learn pypdf python-docx
    # optional, for neural embeddings:
    pip install sentence-transformers
    streamlit run meridian_rag.py

Pipeline
    ingest (PDF / DOCX / TXT / MD) -> sentence-aware chunking with overlap
    -> hybrid index (BM25 + dense vectors) -> reciprocal rank fusion
    -> grounded prompt with numbered passages -> streamed answer with citations

Generators
    Anthropic, OpenAI-compatible endpoints, Ollama (local), or an offline
    extractive mode that needs no model and no key.

Optional: create .streamlit/config.toml with
    [theme]
    base = "dark"
so native widgets match the custom palette from the first paint.
"""

from __future__ import annotations

import hashlib
import base64
import html
import importlib.util
import io
import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Iterator

import numpy as np
import requests
import streamlit as st
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse

try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover
    PdfReader = None
try:
    import docx as docx_lib
except Exception:  # pragma: no cover
    docx_lib = None
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
except Exception:  # pragma: no cover
    TfidfVectorizer = None

HAS_ST = importlib.util.find_spec("sentence_transformers") is not None

def fetch_webpage(url):
    """Fetch a webpage and extract its readable text and links."""
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid HTTP or HTTPS URL.")

    response = requests.get(
        url,
        timeout=15,
        headers={"User-Agent": "Mozilla/5.0 MeridianRAG/1.0"}
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    page_text = soup.get_text(separator=" ", strip=True)

    links = []
    for tag in soup.find_all("a", href=True):
        link = urljoin(url, tag["href"])
        if urlparse(link).scheme in ("http", "https"):
            links.append(link)

    return page_text, list(dict.fromkeys(links))




def fetch_webpage(url):
    """Fetch webpage text and extract links."""
    parsed = urlparse(url)

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("Please enter a valid URL.")

    response = requests.get(
        url,
        timeout=15,
        headers={"User-Agent": "Mozilla/5.0"}
    )
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    page_text = soup.get_text(separator=" ", strip=True)

    links = []
    for tag in soup.find_all("a", href=True):
        link = urljoin(url, tag["href"])
        if urlparse(link).scheme in ("http", "https"):
            links.append(link)

    return page_text, list(dict.fromkeys(links))

def _wide_kwargs() -> dict:
    """Full-width widgets: `width="stretch"` on new Streamlit, `use_container_width` on older."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
        if (major, minor) >= (1, 50):
            return {"width": "stretch"}
    except ValueError:
        pass
    return {"use_container_width": True}


WIDE = _wide_kwargs()

st.set_page_config(
    page_title="Meridian",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Visual system
# Palette: harbour navy, chart-paper sand, sea teal, signal amber for warnings.
# Type: Newsreader (headings, answers), IBM Plex Sans (interface), IBM Plex Mono (data).
# ----------------------------------------------------------------------------

CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&display=swap');

:root {
  --bg: #0b1826;
  --bg-deep: #08121d;
  --panel: #102236;
  --panel-2: #14293f;
  --line: #20384f;
  --line-soft: #1a3045;
  --text: #e6e2d3;
  --text-dim: #aab4bd;
  --muted: #7d8c9a;
  --sand: #d9c9a0;
  --teal: #55b8a8;
  --teal-soft: rgba(85, 184, 168, 0.14);
  --amber: #e0a458;
  --danger: #e07a6e;
  --serif: 'Newsreader', Georgia, serif;
  --sans: 'IBM Plex Sans', system-ui, sans-serif;
  --mono: 'IBM Plex Mono', ui-monospace, monospace;
}

html, body, .stApp, [class*="css"] { font-family: var(--sans); }
.stApp { background: var(--bg); color: var(--text); }
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; padding-bottom: 6rem; max-width: 1120px; }

.stApp p, .stApp li, .stApp span, .stApp label, .stMarkdown { color: var(--text); }
h1, h2, h3, h4 { font-family: var(--serif); font-weight: 500; letter-spacing: -0.01em; color: var(--text); }

/* Sidebar */
section[data-testid="stSidebar"] { background: var(--bg-deep); border-right: 1px solid var(--line-soft); }
section[data-testid="stSidebar"] .block-container { padding-top: 1.4rem; }
[data-testid="stWidgetLabel"] p {
  color: var(--text-dim) !important; font-size: 0.8rem; font-weight: 500; letter-spacing: 0.01em;
}
.side-title {
  font-family: var(--serif); font-size: 1.05rem; color: var(--sand);
  border-bottom: 1px solid var(--line-soft); padding: 0.2rem 0 0.45rem 0; margin: 1.1rem 0 0.7rem 0;
}
.side-note { color: var(--muted); font-size: 0.78rem; line-height: 1.5; }

/* Inputs */
.stTextInput input, .stNumberInput input, .stTextArea textarea,
div[data-baseweb="select"] > div {
  background: var(--panel) !important; border: 1px solid var(--line) !important;
  color: var(--text) !important; border-radius: 6px !important; font-family: var(--sans);
}
.stTextInput input:focus, .stTextArea textarea:focus { border-color: var(--teal) !important; box-shadow: 0 0 0 1px var(--teal) !important; }
div[data-testid="stFileUploader"] section {
  background: var(--panel); border: 1px dashed var(--line); border-radius: 8px;
}
div[data-testid="stFileUploader"] section:hover { border-color: var(--teal); }
div[data-testid="stSlider"] [role="slider"] { background: var(--teal) !important; }

/* Buttons */
.stButton > button, .stDownloadButton > button {
  background: transparent; border: 1px solid var(--line); color: var(--text);
  border-radius: 6px; font-weight: 500; font-family: var(--sans); transition: border-color .15s, color .15s;
}
.stButton > button:hover, .stDownloadButton > button:hover { border-color: var(--teal); color: var(--teal); }
.stButton > button:focus-visible { outline: 2px solid var(--teal); outline-offset: 2px; }

/* View switcher */
div[data-testid="stRadio"] > div[role="radiogroup"] {
  gap: 0.2rem; border-bottom: 1px solid var(--line); padding-bottom: 0;
}
div[data-testid="stRadio"] label {
  padding: 0.5rem 1rem; margin: 0; border-bottom: 2px solid transparent; cursor: pointer; border-radius: 0;
}
div[data-testid="stRadio"] label > div:first-child { display: none; }
div[data-testid="stRadio"] label p { font-weight: 500; font-size: 0.92rem; color: var(--text-dim); }
div[data-testid="stRadio"] label:has(input:checked) { border-bottom-color: var(--sand); }
div[data-testid="stRadio"] label:has(input:checked) p { color: var(--sand); }

/* Expanders and tables */
div[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 8px; background: var(--panel); }
div[data-testid="stExpander"] summary p { color: var(--text-dim); font-size: 0.88rem; }
div[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 8px; }

/* Chat input */
div[data-testid="stChatInput"] { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; }
div[data-testid="stChatInput"] textarea { color: var(--text) !important; font-family: var(--sans); }
div[data-testid="stBottom"] > div, div[data-testid="stBottomBlockContainer"] { background: var(--bg); }

/* Masthead */
.mast { display: flex; align-items: baseline; justify-content: space-between; gap: 2rem; margin-bottom: 1.4rem; }
.mast h1 { font-size: 2.5rem; margin: 0; line-height: 1; color: var(--sand); }
.mast p { margin: 0.45rem 0 0 0; color: var(--text-dim); font-size: 0.95rem; max-width: 46ch; line-height: 1.5; }
.mast .coords { font-family: var(--mono); font-size: 0.72rem; color: var(--muted); text-align: right; line-height: 1.7; }

/* Status strip */
.strip { display: grid; grid-template-columns: repeat(4, 1fr); border: 1px solid var(--line); border-radius: 8px; margin-bottom: 1.4rem; background: var(--panel); }
.strip > div { padding: 0.8rem 1rem; border-right: 1px solid var(--line-soft); min-width: 0; }
.strip > div:last-child { border-right: 0; }
.strip .k { color: var(--muted); font-size: 0.74rem; }
.strip .v { font-family: var(--mono); font-size: 0.92rem; color: var(--text); margin-top: 0.2rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
@media (max-width: 760px) { .strip { grid-template-columns: repeat(2, 1fr); } .mast { flex-direction: column; } .mast .coords { text-align: left; } }

/* Conversation */
.turn-q { margin: 1.6rem 0 0.7rem 0; padding-left: 1rem; border-left: 2px solid var(--sand); }
.turn-q .who { color: var(--muted); font-size: 0.76rem; margin-bottom: 0.2rem; }
.turn-q .q { font-family: var(--serif); font-size: 1.3rem; line-height: 1.4; color: var(--text); }
.turn-a .who { color: var(--teal); font-size: 0.76rem; margin: 0.9rem 0 0.2rem 1rem; }
.answer { font-family: var(--serif); font-size: 1.08rem; line-height: 1.72; color: var(--text); margin-left: 1rem; max-width: 72ch; }
.answer p, .answer li { font-family: var(--serif); font-size: 1.08rem; line-height: 1.72; }
.answer code { font-family: var(--mono); font-size: 0.86em; background: var(--panel-2); padding: 0.1em 0.35em; border-radius: 4px; }

/* Footnote style citation marker */
.cite {
  display: inline-block; font-family: var(--mono); font-size: 0.68rem; font-weight: 500;
  color: var(--bg); background: var(--teal); border-radius: 3px; padding: 0 0.32em; margin: 0 0.1em;
  vertical-align: super; line-height: 1.35;
}
.trace { font-family: var(--mono); font-size: 0.72rem; color: var(--muted); margin: 0.6rem 0 0.5rem 1rem; }

/* Evidence notes */
.src { border-left: 2px solid var(--line); padding: 0.1rem 0 0.1rem 0.9rem; margin: 0.9rem 0 1.1rem 0.2rem; }
.src-head { display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 0.4rem; }
.src-doc { color: var(--sand); font-weight: 500; font-size: 0.88rem; }
.src-loc { color: var(--muted); font-family: var(--mono); font-size: 0.72rem; }
.gauge { margin-left: auto; display: inline-flex; align-items: center; gap: 0.5rem; font-family: var(--mono); font-size: 0.72rem; color: var(--text-dim); }
.gauge i { display: inline-block; width: 64px; height: 4px; background: var(--line); border-radius: 2px; position: relative; overflow: hidden; }
.gauge i b { position: absolute; inset: 0 auto 0 0; background: var(--teal); }
.src-text { color: var(--text-dim); font-size: 0.88rem; line-height: 1.65; max-width: 80ch; }
.src-text mark { background: rgba(217, 201, 160, 0.22); color: var(--text); padding: 0 0.1em; border-radius: 2px; }
.ranks { font-family: var(--mono); font-size: 0.68rem; color: var(--muted); margin-top: 0.35rem; }

/* Empty and notices */
.empty { border: 1px dashed var(--line); border-radius: 10px; padding: 2rem 2rem 1.6rem 2rem; background: var(--panel); }
.empty h3 { margin: 0 0 0.5rem 0; font-size: 1.4rem; color: var(--sand); }
.empty p { color: var(--text-dim); max-width: 60ch; line-height: 1.6; }
.empty ol { color: var(--text-dim); line-height: 1.9; padding-left: 1.2rem; margin-bottom: 0; }
.notice { border: 1px solid var(--line); border-left: 3px solid var(--amber); border-radius: 6px; padding: 0.6rem 0.9rem; color: var(--text-dim); font-size: 0.86rem; margin: 0.6rem 0 0.6rem 1rem; }
.notice.err { border-left-color: var(--danger); }
.hint { color: var(--muted); font-size: 0.86rem; margin: 1rem 0 0.4rem 0; }
"""

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Text utilities
# ----------------------------------------------------------------------------

STOP = set(
    "a an and are as at be but by for from has have how i if in into is it its of on or "
    "that the their then there these this to was we were what when where which who why "
    "will with you your about can do does did not no so than too very".split()
)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _stem(w: str) -> str:
    for suf in ("ings", "ing", "edly", "ed", "es", "s"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[: -len(suf)]
    return w


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP and len(t) > 1]


def query_terms(q: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", q.lower()) if t not in STOP and len(t) > 2]


def highlight(text: str, terms: list[str]) -> str:
    esc = html.escape(text)
    if not terms:
        return esc
    pat = re.compile(r"\b(" + "|".join(re.escape(t) for t in sorted(set(terms), key=len, reverse=True)) + r")\w*", re.I)
    return pat.sub(lambda m: f"<mark>{m.group(0)}</mark>", esc)


# ----------------------------------------------------------------------------
# Ingestion
# ----------------------------------------------------------------------------


@dataclass
class Chunk:
    cid: int
    doc: str
    page: int | None
    pos: int
    text: str


def parse_file(name: str, data: bytes) -> list[tuple[int | None, str]]:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else "txt"
    if ext == "pdf":
        if PdfReader is None:
            raise RuntimeError("pypdf is not installed (pip install pypdf)")
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append((i, text))
        if not pages:
            raise RuntimeError("no extractable text (scanned PDFs need OCR first)")
        return pages
    if ext == "docx":
        if docx_lib is None:
            raise RuntimeError("python-docx is not installed (pip install python-docx)")
        d = docx_lib.Document(io.BytesIO(data))
        return [(None, "\n".join(p.text for p in d.paragraphs))]
    return [(None, data.decode("utf-8", "replace"))]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    text = re.sub(r"[ \t]+", " ", text)
    sents = [s.strip() for s in SENT_SPLIT.split(text) if s and s.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for s in sents:
        words = s.split()
        parts = [s] if len(words) <= size else [" ".join(words[i : i + size]) for i in range(0, len(words), size)]
        for part in parts:
            pw = len(part.split())
            if cur and cur_w + pw > size:
                chunks.append(" ".join(cur))
                keep, kw = [], 0
                for prev in reversed(cur):
                    w = len(prev.split())
                    if kw + w > overlap:
                        break
                    keep.insert(0, prev)
                    kw += w
                cur, cur_w = keep, kw
            cur.append(part)
            cur_w += pw
    if cur:
        chunks.append(" ".join(cur))
    return [c for c in chunks if len(c.split()) >= 3]


# ----------------------------------------------------------------------------
# Hybrid index
# ----------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def load_st_model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@dataclass
class Hit:
    chunk: Chunk
    rel: float
    lex: float
    sem: float
    lex_rank: int
    sem_rank: int


class Index:
    def __init__(self, chunks: list[Chunk], backend: str):
        self.chunks = chunks
        self.backend = backend
        self.n = len(chunks)
        texts = [c.text for c in chunks]

        toks = [tokenize(t) for t in texts]
        self.tf = [Counter(t) for t in toks]
        self.dl = np.array([len(t) for t in toks], dtype=float)
        self.avgdl = float(self.dl.mean()) if self.n else 1.0
        df: Counter = Counter()
        for c in self.tf:
            df.update(c.keys())
        self.idf = {t: math.log(1 + (self.n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

        self.mode = "lexical"
        self.mat = None
        self.vec = None
        self.model = None
        if backend == "Sentence Transformers" and HAS_ST:
            self.model = load_st_model()
            self.mat = self.model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
            self.mode = "neural"
        elif TfidfVectorizer is not None:
            try:
                self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), stop_words="english")
                self.mat = self.vec.fit_transform(texts)
                self.mode = "tfidf"
            except ValueError:
                self.vec, self.mat = None, None

    def lexical_scores(self, q: str, k1: float = 1.4, b: float = 0.75) -> np.ndarray:
        qt = set(tokenize(q))
        s = np.zeros(self.n)
        for i, tf in enumerate(self.tf):
            norm = k1 * (1 - b + b * self.dl[i] / (self.avgdl or 1))
            for t in qt:
                f = tf.get(t)
                if f:
                    s[i] += self.idf[t] * f * (k1 + 1) / (f + norm)
        return s

    def semantic_scores(self, q: str) -> np.ndarray:
        if self.mat is None:
            return np.zeros(self.n)
        if self.mode == "neural":
            qv = self.model.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
            return np.asarray(self.mat @ qv, dtype=float)
        qv = self.vec.transform([q])
        return (self.mat @ qv.T).toarray().ravel()

    @staticmethod
    def _ranks(s: np.ndarray) -> np.ndarray:
        r = np.zeros(len(s), dtype=int)
        for pos, i in enumerate(np.argsort(-s), 1):
            if s[i] > 0:
                r[i] = pos
        return r

    def search(self, q: str, k: int, alpha: float, min_rel: float) -> list[Hit]:
        if not self.n or not q.strip():
            return []
        lex, sem = self.lexical_scores(q), self.semantic_scores(q)
        if self.mat is None:
            alpha = 0.0
        lr, sr = self._ranks(lex), self._ranks(sem)
        fused = np.zeros(self.n)
        for i in range(self.n):
            if lr[i]:
                fused[i] += (1 - alpha) / (60 + lr[i])
            if sr[i]:
                fused[i] += alpha / (60 + sr[i])
        lex_abs = 1 - np.exp(-lex / 8.0)
        rel = (1 - alpha) * lex_abs + alpha * np.clip(sem, 0, 1)
        hits = []
        for i in np.argsort(-fused):
            if fused[i] <= 0 or rel[i] < min_rel:
                continue
            hits.append(Hit(self.chunks[i], float(rel[i]), float(lex[i]), float(sem[i]), int(lr[i]), int(sr[i])))
            if len(hits) >= k:
                break
        return hits


def build_index(sources: list[tuple[str, bytes]], size: int, overlap: int, backend: str):
    chunks: list[Chunk] = []
    docs, errors = [], []
    for name, data in sources:
        try:
            pages = parse_file(name, data)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{name}: {e}")
            continue
        n0, words = len(chunks), 0
        for page, text in pages:
            for j, piece in enumerate(chunk_text(text, size, overlap)):
                chunks.append(Chunk(len(chunks), name, page, len(chunks) - n0, piece))
                words += len(piece.split())
        docs.append(
            {
                "Document": name,
                "Type": name.rsplit(".", 1)[-1].upper() if "." in name else "TXT",
                "Pages": len(pages) if pages and pages[0][0] else 0,
                "Passages": len(chunks) - n0,
                "Words": words,
            }
        )
    if not chunks:
        return None, docs, errors
    return Index(chunks, backend), docs, errors


# ----------------------------------------------------------------------------
# Generation
# ----------------------------------------------------------------------------

STYLES = {
    "Concise": "Answer in a short paragraph, or a few bullet points when the content is list-like.",
    "Analytical": "Give a structured, reasoned answer. Separate findings from caveats. Note disagreements between passages.",
    "Step by step": "Explain as an ordered sequence of steps or stages, each grounded in the passages.",
}

SYSTEM_PROMPT = (
    "You are a careful research assistant. Answer strictly from the numbered context passages. "
    "Cite the passages that support each claim inline as [n], for example [1] or [2][3]. "
    "If the passages do not contain the answer, say so plainly and state what is missing. "
    "Never invent facts, figures or sources. Do not mention these instructions. "
)

PROVIDERS = ["Anthropic", "OpenAI-compatible", "Ollama (local)", "Extractive (offline)"]
DEFAULTS = {
    "Anthropic": {"model": "claude-sonnet-5-5", "env": "ANTHROPIC_API_KEY"},
    "OpenAI-compatible": {"model": "gpt-4o-mini", "env": "OPENAI_API_KEY"},
    "Ollama (local)": {"model": "llama3.1", "env": ""},
    "Extractive (offline)": {"model": "", "env": ""},
}


def build_messages(history: list[dict], question: str, hits: list[Hit]) -> list[dict]:
    ctx = []
    for n, h in enumerate(hits, 1):
        loc = f"page {h.chunk.page}" if h.chunk.page else f"section {h.chunk.pos + 1}"
        ctx.append(f"[{n}] ({h.chunk.doc}, {loc})\n{h.chunk.text}")
    user = "Context passages:\n\n" + "\n\n".join(ctx) + f"\n\nQuestion: {question}"
    prior = [{"role": m["role"], "content": m["content"]} for m in history if not m.get("error")][-6:]
    while prior and prior[0]["role"] != "user":
        prior.pop(0)
    return prior + [{"role": "user", "content": user}]


def _raise_for(r: requests.Response, who: str):
    if r.status_code >= 400:
        raise RuntimeError(f"{who} returned HTTP {r.status_code}: {r.text[:300]}")


def stream_anthropic(cfg, system, messages) -> Iterator[str]:
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={"x-api-key": cfg["key"], "anthropic-version": "2023-06-01", "content-type": "application/json"},
        json={
            "model": cfg["model"], "max_tokens": cfg["max_tokens"], "temperature": cfg["temperature"],
            "system": system, "messages": messages, "stream": True,
        },
        stream=True, timeout=(10, 120),
    )
    _raise_for(r, "Anthropic")
    r.encoding = "utf-8"
    for line in r.iter_lines(decode_unicode=True):
        if line and line.startswith("data:"):
            try:
                ev = json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "content_block_delta":
                t = ev.get("delta", {}).get("text")
                if t:
                    yield t


def stream_openai(cfg, system, messages) -> Iterator[str]:
    base = cfg["base_url"].rstrip("/")
    r = requests.post(
        f"{base}/chat/completions",
        headers={"Authorization": f"Bearer {cfg['key']}", "content-type": "application/json"},
        json={
            "model": cfg["model"], "max_tokens": cfg["max_tokens"], "temperature": cfg["temperature"],
            "messages": [{"role": "system", "content": system}] + messages, "stream": True,
        },
        stream=True, timeout=(10, 120),
    )
    _raise_for(r, "Endpoint")
    r.encoding = "utf-8"
    for line in r.iter_lines(decode_unicode=True):
        if line and line.startswith("data:"):
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                ev = json.loads(payload)
                t = ev["choices"][0]["delta"].get("content")
            except (json.JSONDecodeError, KeyError, IndexError):
                continue
            if t:
                yield t


def stream_ollama(cfg, system, messages) -> Iterator[str]:
    base = cfg["base_url"].rstrip("/")
    r = requests.post(
        f"{base}/api/chat",
        json={
            "model": cfg["model"], "stream": True,
            "options": {"temperature": cfg["temperature"], "num_predict": cfg["max_tokens"]},
            "messages": [{"role": "system", "content": system}] + messages,
        },
        stream=True, timeout=(10, 300),
    )
    _raise_for(r, "Ollama")
    r.encoding = "utf-8"
    for line in r.iter_lines(decode_unicode=True):
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = ev.get("message", {}).get("content")
        if t:
            yield t
        if ev.get("done"):
            break


def stream_extractive(question: str, hits: list[Hit]) -> Iterator[str]:
    terms = set(tokenize(question))
    scored = []
    for n, h in enumerate(hits, 1):
        for s in SENT_SPLIT.split(h.chunk.text):
            s = s.strip()
            wc = len(s.split())
            if wc < 5:
                continue
            ov = len(terms & set(tokenize(s)))
            if ov:
                scored.append((ov / (1 + 0.02 * wc), n, s))
    scored.sort(reverse=True)
    seen, uniq = set(), []
    for item in scored:
        if item[2] not in seen:
            seen.add(item[2])
            uniq.append(item)
    top = sorted(uniq[:4], key=lambda x: x[1])
    if not top:
        yield "The retrieved passages do not contain a direct statement that answers this question."
        return
    yield "The most relevant statements in the retrieved passages:\n\n"
    for _, n, s in top:
        yield f"- {s} [{n}]\n"


def generate(cfg, question, hits, history) -> Iterator[str]:
    if cfg["provider"] == "Extractive (offline)":
        yield from stream_extractive(question, hits)
        return
    system = SYSTEM_PROMPT + STYLES[cfg["style"]]
    msgs = build_messages(history, question, hits)
    fn = {"Anthropic": stream_anthropic, "OpenAI-compatible": stream_openai, "Ollama (local)": stream_ollama}[cfg["provider"]]
    yield from fn(cfg, system, msgs)


def answer_image(cfg, question, image_file):
    if cfg["provider"] != "OpenAI-compatible":
        raise ValueError(
            "For image questions, select OpenAI-compatible "
            "and use a vision-capable model."
        )

    if not cfg["key"]:
        raise ValueError("Please enter your OpenAI API key.")

    image_bytes = image_file.getvalue()
    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    mime_type = image_file.type or "image/png"

    response = requests.post(
        f"{cfg['base_url'].rstrip('/')}/chat/completions",
        headers={
            "Authorization": f"Bearer {cfg['key']}",
            "Content-Type": "application/json"
        },
        json={
            "model": cfg["model"],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": question
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": (
                                    f"data:{mime_type};base64,"
                                    f"{image_base64}"
                                )
                            }
                        }
                    ]
                }
            ],
            "max_tokens": cfg["max_tokens"],
            "temperature": cfg["temperature"]
        },
        timeout=120
    )

    response.raise_for_status()

    result = response.json()
    return result["choices"][0]["message"]["content"]


# ----------------------------------------------------------------------------
# Sample corpus
# ----------------------------------------------------------------------------

SAMPLE_DOCS = {
    "rag_primer.md": """# Retrieval-augmented generation
Retrieval-augmented generation (RAG) combines a language model with an external knowledge source. At query time the system retrieves passages relevant to the question and places them in the prompt, so the model answers from supplied evidence instead of relying only on what it memorised during training.
A typical pipeline has five stages. Documents are parsed into text. The text is split into chunks. Each chunk is indexed for search. The question is used to retrieve the best chunks. Finally the model writes an answer that cites those chunks.
RAG reduces hallucination because every claim can be traced to a source passage. It also lets teams update knowledge by re-indexing documents, without retraining the model. The main failure mode is retrieval miss: if the right passage is not retrieved, the model cannot use it, and may produce a confident but unsupported answer.
Hybrid retrieval combines lexical search such as BM25 with dense vector search. Lexical search is strong on exact terms, names and identifiers. Dense search is strong on paraphrase and meaning. Reciprocal rank fusion merges the two ranked lists without needing their scores to be on the same scale.""",
    "chunking_and_evaluation.md": """# Chunking and evaluation
Chunk size is a trade-off. Small chunks of around 100 to 150 words give precise matches but may lose surrounding context. Large chunks of 400 words or more keep context but dilute the signal and consume prompt budget. A chunk overlap of 10 to 20 percent helps when an answer straddles a boundary.
Sentence-aware chunking avoids cutting a sentence in half, which keeps each passage readable and quotable.
Evaluation should measure retrieval and generation separately. For retrieval, recall at k measures whether the gold passage appears in the top k results, and mean reciprocal rank rewards placing it higher. For generation, faithfulness measures whether every claim is supported by the retrieved context, and answer relevance measures whether the response addresses the question.
A small hand-written set of 30 to 50 question and passage pairs is usually enough to catch regressions when changing chunk size, embedding model or fusion weights.""",
}

# ----------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------


def with_cites(text: str) -> str:
    return re.sub(r"\[(\d{1,2})\]", r'<span class="cite">\1</span>', text)


def source_note(n: int, s: dict, terms: list[str]) -> str:
    pct = int(round(min(max(s["rel"], 0), 1) * 100))
    lr = f"lexical rank {s['lex_rank']}" if s["lex_rank"] else "lexical rank none"
    sr = f"semantic rank {s['sem_rank']}" if s["sem_rank"] else "semantic rank none"
    return (
        f'<div class="src"><div class="src-head"><span class="cite">{n}</span>'
        f'<span class="src-doc">{html.escape(s["doc"])}</span><span class="src-loc">{html.escape(s["loc"])}</span>'
        f'<span class="gauge">relevance {pct}<i><b style="width:{pct}%"></b></i></span></div>'
        f'<div class="src-text">{highlight(s["text"], terms)}</div>'
        f'<div class="ranks">{lr} / {sr}</div></div>'
    )


def hit_to_source(h: Hit) -> dict:
    c = h.chunk
    return {
        "doc": c.doc, "loc": f"page {c.page}" if c.page else f"section {c.pos + 1}",
        "rel": h.rel, "lex_rank": h.lex_rank, "sem_rank": h.sem_rank, "text": c.text,
    }


def render_question(text: str):
    st.markdown(
        f'<div class="turn-q"><div class="who">Question</div><div class="q">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )


def render_extras(m: dict):
    meta = m.get("meta", {})
    if meta.get("trace"):
        st.markdown(f'<div class="trace">{html.escape(meta["trace"])}</div>', unsafe_allow_html=True)
    if meta.get("notice"):
        st.markdown(f'<div class="notice">{html.escape(meta["notice"])}</div>', unsafe_allow_html=True)
    srcs = m.get("sources") or []
    if srcs:
        terms = query_terms(meta.get("query", ""))
        with st.expander(f"Evidence: {len(srcs)} passages"):
            st.markdown("".join(source_note(i, s, terms) for i, s in enumerate(srcs, 1)), unsafe_allow_html=True)


def render_assistant(m: dict):
    st.markdown('<div class="turn-a"><div class="who">Response</div></div>', unsafe_allow_html=True)
    if m.get("error"):
        st.markdown(f'<div class="notice err">{html.escape(m["content"])}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="answer">\n\n{with_cites(m["content"])}\n\n</div>', unsafe_allow_html=True)
    render_extras(m)


def export_markdown(messages: list[dict]) -> str:
    out = ["# Meridian session export\n"]
    for m in messages:
        if m["role"] == "user":
            out.append(f"## Question\n\n{m['content']}\n")
        else:
            out.append(f"### Response\n\n{m['content']}\n")
            for i, s in enumerate(m.get("sources") or [], 1):
                out.append(f"> [{i}] {s['doc']} ({s['loc']}): {s['text']}\n")
    return "\n".join(out)


# ----------------------------------------------------------------------------
# State
# ----------------------------------------------------------------------------

ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("index", None)
ss.setdefault("docs", [])
ss.setdefault("errors", [])
ss.setdefault("sig", None)
ss.setdefault("use_sample", False)
ss.setdefault("pending", None)

# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------

with st.sidebar:
    st.markdown('<div class="mast"><h1 style="font-size:1.6rem">Meridian</h1></div>', unsafe_allow_html=True)

    st.markdown('<div class="side-title">Library</div>', unsafe_allow_html=True)
    files = st.file_uploader(
        "Add documents", type=["pdf", "txt", "md", "docx"], accept_multiple_files=True, label_visibility="collapsed"
    )
    c1, c2 = st.columns(2)
    if c1.button("Load samples", **WIDE):
        ss.use_sample = True
    if c2.button("Clear samples", **WIDE):
        ss.use_sample = False

    with st.expander("Indexing options"):
        chunk_size = st.slider("Passage length (words)", 60, 500, 160, 10)
        overlap = st.slider("Overlap (words)", 0, 120, 30, 5)
        backend_opts = ["TF-IDF"] + (["Sentence Transformers"] if HAS_ST else [])
        backend = st.selectbox("Semantic backend", backend_opts)
        if not HAS_ST:
            st.markdown(
                '<div class="side-note">Install sentence-transformers for neural embeddings.</div>',
                unsafe_allow_html=True,
            )

    st.markdown('<div class="side-title">Retrieval</div>', unsafe_allow_html=True)
    top_k = st.slider("Passages to retrieve", 1, 12, 5)
    alpha = st.slider("Balance: keyword to meaning", 0.0, 1.0, 0.5, 0.05)
    min_rel = st.slider("Minimum relevance", 0.0, 0.6, 0.05, 0.01)

    st.markdown('<div class="side-title">Generator</div>', unsafe_allow_html=True)
    provider = st.selectbox("Provider", PROVIDERS, index=3 if not os.environ.get("ANTHROPIC_API_KEY") else 0)
    dflt = DEFAULTS[provider]
    cfg = {"provider": provider, "model": "", "key": "", "base_url": "", "temperature": 0.2, "max_tokens": 900, "style": "Concise"}
    if provider != "Extractive (offline)":
        cfg["model"] = st.text_input("Model", value=dflt["model"], key=f"model_{provider}")
        if provider in ("Anthropic", "OpenAI-compatible"):
            secret = ""
            try:
                secret = st.secrets.get(dflt["env"], "")
            except Exception:  # noqa: BLE001
                pass
            cfg["key"] = st.text_input(
                "API key", type="password", value=os.environ.get(dflt["env"], "") or secret, key=f"key_{provider}"
            )
        if provider == "OpenAI-compatible":
            cfg["base_url"] = st.text_input("Base URL", value="https://api.openai.com/v1", key="base_openai")
        if provider == "Ollama (local)":
            cfg["base_url"] = st.text_input("Server URL", value="http://localhost:11434", key="base_ollama")
        cfg["style"] = st.selectbox("Answer style", list(STYLES))
        cfg["temperature"] = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
        cfg["max_tokens"] = st.slider("Maximum answer length (tokens)", 200, 3000, 900, 100)

    st.markdown('<div class="side-title">Session</div>', unsafe_allow_html=True)
    s1, s2 = st.columns(2)
    if s1.button("Clear chat", **WIDE):
        ss.messages = []
        st.rerun()
    s2.download_button(
        "Export", export_markdown(ss.messages), file_name="meridian_session.md",
        mime="text/markdown", **WIDE, disabled=not ss.messages,
    )

# ----------------------------------------------------------------------------
# Index lifecycle
# ----------------------------------------------------------------------------

sources: list[tuple[str, bytes]] = [(f.name, f.getvalue()) for f in (files or [])]
if ss.use_sample:
    sources += [(n, t.encode("utf-8")) for n, t in SAMPLE_DOCS.items()]

h = hashlib.sha1()
for n, d in sources:
    h.update(n.encode())
    h.update(hashlib.sha1(d).digest())
h.update(f"{chunk_size}|{overlap}|{backend}".encode())
sig = h.hexdigest()

if sig != ss.sig:
    if sources:
        with st.spinner("Indexing documents"):
            ss.index, ss.docs, ss.errors = build_index(sources, chunk_size, overlap, backend)
    else:
        ss.index, ss.docs, ss.errors = None, [], []
    ss.sig = sig

idx: Index | None = ss.index

with st.sidebar:
    for e in ss.errors:
        st.markdown(f'<div class="notice err" style="margin-left:0">{html.escape(e)}</div>', unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# Masthead and status
# ----------------------------------------------------------------------------

st.markdown(
    """
<div class="mast">
  <div>
    <h1>Meridian</h1>
    <p>Ask questions of your own documents. Every answer carries numbered citations that open to the exact passage.</p>
  </div>
  <div class="coords">hybrid retrieval<br>reciprocal rank fusion<br>streamed generation</div>
</div>
""",
    unsafe_allow_html=True,
)

mode_label = {"neural": "BM25 + neural", "tfidf": "BM25 + TF-IDF", "lexical": "BM25 only"}.get(idx.mode if idx else "", "not built")
gen_label = provider if provider == "Extractive (offline)" else f"{cfg['model'] or provider}"
st.markdown(
    f"""
<div class="strip">
  <div><div class="k">Documents</div><div class="v">{len(ss.docs)}</div></div>
  <div><div class="k">Passages</div><div class="v">{idx.n if idx else 0}</div></div>
  <div><div class="k">Retrieval</div><div class="v">{html.escape(mode_label)}</div></div>
  <div><div class="k">Generator</div><div class="v">{html.escape(gen_label)}</div></div>
</div>
""",
    unsafe_allow_html=True,
)

view = st.radio("View", ["Workspace", "Library", "Retrieval lab", "Web Research"], horizontal=True, label_visibility="collapsed")
# ----------------------------------------------------------------------------
# Views
# ----------------------------------------------------------------------------

prompt = None
if view == "Workspace":
    typed = st.chat_input("Ask a question about your documents", disabled=idx is None)
    prompt = typed or ss.pending
    ss.pending = None

    if idx is None:
        st.markdown(
            """
<div class="empty">
  <h3>No documents indexed yet</h3>
  <p>Meridian answers only from the documents you give it, and shows the passages behind every claim.</p>
  <ol>
    <li>Upload PDF, DOCX, TXT or Markdown files in the sidebar, or choose Load samples.</li>
    <li>Choose a generator. Extractive mode works offline with no key.</li>
    <li>Ask a question and open the evidence panel to verify the answer.</li>
  </ol>
</div>
""",
            unsafe_allow_html=True,
        )
    else:
        if not ss.messages and not prompt:
            st.markdown('<div class="hint">Start with a question, or try one of these.</div>', unsafe_allow_html=True)
            starters = [
                "What are the main points across these documents?",
                "Which terms or concepts are defined, and how?",
                "What limitations or risks are mentioned?",
            ]
            cols = st.columns(len(starters))
            for col, s in zip(cols, starters):
                if col.button(s, **WIDE):
                    ss.pending = s
                    st.rerun()

        for m in ss.messages:
            if m["role"] == "user":
                render_question(m["content"])
            else:
                render_assistant(m)

        if prompt:
            history = list(ss.messages)
            render_question(prompt)
            ss.messages.append({"role": "user", "content": prompt})

            retrieval_query = prompt
            prev_q = [m["content"] for m in history if m["role"] == "user"]
            if prev_q and len(prompt.split()) < 7:
                retrieval_query = prev_q[-1] + " " + prompt

            t0 = time.perf_counter()
            hits = idx.search(retrieval_query, top_k, alpha, min_rel)
            t_ret = (time.perf_counter() - t0) * 1000

            st.markdown('<div class="turn-a"><div class="who">Response</div></div>', unsafe_allow_html=True)
            holder = st.empty()
            text, ttft, error, notice = "", None, False, ""
            t1 = time.perf_counter()

            use_cfg = dict(cfg)
            if provider in ("Anthropic", "OpenAI-compatible") and not cfg["key"]:
                use_cfg["provider"] = "Extractive (offline)"
                notice = "No API key is set for the selected provider, so this answer was assembled from the passages directly."

            if not hits:
                text = (
                    "No passages met the relevance threshold for this question. "
                    "Rephrase it, lower the minimum relevance, or add documents that cover the topic."
                )
                holder.markdown(f'<div class="answer">\n\n{text}\n\n</div>', unsafe_allow_html=True)
            else:
                try:
                    for piece in generate(use_cfg, prompt, hits, history):
                        if ttft is None:
                            ttft = (time.perf_counter() - t1) * 1000
                        text += piece
                        holder.markdown(
                            f'<div class="answer">\n\n{with_cites(text)} &#9612;\n\n</div>', unsafe_allow_html=True
                        )
                    holder.markdown(f'<div class="answer">\n\n{with_cites(text)}\n\n</div>', unsafe_allow_html=True)
                    if not text.strip():
                        error, text = True, "The model returned an empty response. Check the model name and try again."
                except requests.exceptions.ConnectionError:
                    error, text = True, f"Could not reach the {provider} endpoint. Check the URL, your network and that the server is running."
                except Exception as e:  # noqa: BLE001
                    error, text = True, f"Generation failed: {e}"

            total = (time.perf_counter() - t1) * 1000
            trace = f"retrieved {len(hits)} passages in {t_ret:.0f} ms"
            if ttft is not None:
                trace += f", first token {ttft:.0f} ms"
            trace += f", generation {total / 1000:.1f} s, {use_cfg['provider']}"
            msg = {
                "role": "assistant", "content": text, "error": error,
                "sources": [hit_to_source(x) for x in hits],
                "meta": {"trace": trace, "notice": notice, "query": retrieval_query},
            }
            ss.messages.append(msg)
            if error:
                holder.markdown(f'<div class="notice err">{html.escape(text)}</div>', unsafe_allow_html=True)
            render_extras(msg)

elif view == "Library":
    if idx is None:
        st.markdown('<div class="hint">No documents are indexed. Add files in the sidebar.</div>', unsafe_allow_html=True)
    else:
        st.dataframe(ss.docs, hide_index=True, **WIDE)
        names = [d["Document"] for d in ss.docs]
        pick = st.selectbox("Inspect passages from", names)
        chunks = [c for c in idx.chunks if c.doc == pick]
        if chunks:
            i = st.slider("Passage", 1, len(chunks), 1) if len(chunks) > 1 else 1
            c = chunks[i - 1]
            loc = f"page {c.page}" if c.page else f"section {c.pos + 1}"
            st.markdown(
                f'<div class="src"><div class="src-head"><span class="src-doc">{html.escape(c.doc)}</span>'
                f'<span class="src-loc">{loc}, {len(c.text.split())} words</span></div>'
                f'<div class="src-text">{html.escape(c.text)}</div></div>',
                unsafe_allow_html=True,
            )
        
elif view == "Web Research":
    st.markdown("### Web Research")
    st.write("Enter a webpage URL to read its content.")

    seed_url = st.text_input(
        "Enter starting URL",
        placeholder="https://example.com"
    )

    if st.button("Read Webpage"):
        if not seed_url.strip():
            st.warning("Please enter a URL.")
        else:
            try:
                with st.spinner("Reading webpages..."):
                    page_text, page_links = fetch_webpage(seed_url)

                    research_pages = [
                        {"url": seed_url, "text": page_text}
                    ]

                    visited = {seed_url}

                    for link in page_links:
                        if len(research_pages) >= 6:
                            break

                        if link in visited:
                            continue

                        visited.add(link)

                        try:
                            linked_text, _ = fetch_webpage(link)

                            if linked_text.strip():
                                research_pages.append({
                                    "url": link,
                                    "text": linked_text
                                })
                        except Exception:
                            continue

                st.session_state["research_pages"] = research_pages
                st.success(
                    f"Successfully read {len(research_pages)} webpages!"
                )

            except Exception as e:
                st.error(f"Could not read webpage: {e}")

    if "research_pages" in st.session_state:
        st.subheader("Research Results")

        for i, page in enumerate(
            st.session_state["research_pages"], start=1
        ):
            with st.expander(f"Source {i}: {page['url']}"):
                st.markdown(f"[Open webpage]({page['url']})")
                st.write(page["text"][:3000])

        st.divider()
        web_question = st.text_input(
            "Enter your question",
            key="web_research_question"
        )

        if st.button("Get Answer", key="web_research_ask"):
            if not web_question.strip():
                st.warning("Please enter a question.")
            else:
                web_sources = [
                    (
                        f"Web Source {i} - {page['url']}",
                        page["text"].encode("utf-8")
                    )
                    for i, page in enumerate(
                        st.session_state["research_pages"], start=1
                    )
                ]

                with st.spinner("Analyzing webpages..."):
                    web_idx, _, errors = build_index(
                        web_sources, chunk_size, overlap, backend
                    )

                    if web_idx is None:
                        st.error("Could not create a webpage index.")
                    else:
                        web_hits = web_idx.search(
                            web_question, top_k, alpha, min_rel
                        )

                        if not web_hits:
                            st.warning(
                                "No relevant information found in these webpages."
                            )
                        else:
                            web_cfg = dict(cfg)

                            if provider in (
                                "Anthropic", "OpenAI-compatible"
                            ) and not cfg["key"]:
                                web_cfg["provider"] = "Extractive (offline)"

                            answer = "".join(
                                generate(web_cfg, web_question, web_hits, [])
                            )

                            st.session_state["web_research_answer"] = answer

        if st.session_state.get("web_research_answer"):
            st.subheader("Answer")
            st.markdown(
                st.session_state["web_research_answer"]
            )
            
            
        st.divider()
        st.subheader("Ask Questions About an Image")

        uploaded_image = st.file_uploader(
            "Upload an image",
            type=["png", "jpg", "jpeg", "webp"],
            key="web_research_image"
        )

        if uploaded_image is not None:
            st.image(
                uploaded_image,
                caption="Uploaded Image",
                use_container_width=True
            )

            image_question = st.text_input(
                "What would you like to know about this image?",
                value="Describe this image in detail.",
                key="web_research_image_question"
            )

            if st.button("Ask About Image", key="ask_about_image"):
                if not image_question.strip():
                    st.warning("Please enter a question.")
                else:
                    try:
                        with st.spinner("Analyzing image..."):
                            image_answer = answer_image(
                                cfg,
                                image_question,
                                uploaded_image
                            )

                        st.subheader("Image Answer")
                        st.markdown(image_answer)

                    except Exception as e:
                        st.error(f"Image analysis failed: {e}")


else:

    st.markdown(
        '<div class="hint">Run retrieval without generation to see how keyword and semantic rankings combine.</div>',
        unsafe_allow_html=True,
    )
    q = st.text_input("Search query", placeholder="Type a query and press Enter", label_visibility="collapsed")
    if idx is None:
        st.markdown('<div class="notice">Index documents first.</div>', unsafe_allow_html=True)
    elif q:
        t0 = time.perf_counter()
        
        hits = idx.search(q, max(top_k, 8), alpha, min_rel)
        ms = (time.perf_counter() - t0) * 1000
        st.markdown(f'<div class="trace" style="margin-left:0">{len(hits)} results in {ms:.0f} ms</div>', unsafe_allow_html=True)
        if hits:
            rows = [
                {
                    "Rank": i, "Document": x.chunk.doc,
                    "Location": f"page {x.chunk.page}" if x.chunk.page else f"section {x.chunk.pos + 1}",
                    "Relevance": round(x.rel, 3), "Lexical rank": x.lex_rank or None, "Semantic rank": x.sem_rank or None,
                    "BM25": round(x.lex, 2), "Cosine": round(x.sem, 3), "Preview": x.chunk.text[:110] + "...",
                }
                for i, x in enumerate(hits, 1)
            ]
            st.dataframe(rows, hide_index=True, **WIDE)
            terms = query_terms(q)
            st.markdown("".join(source_note(i, hit_to_source(x), terms) for i, x in enumerate(hits, 1)), unsafe_allow_html=True)
        else:
            st.markdown('<div class="notice">No passages matched. Lower the minimum relevance or rephrase.</div>', unsafe_allow_html=True)

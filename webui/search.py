#!/usr/bin/env python3
"""Zero-key, zero-CAPTCHA local federated web search + SSRF-safe page reader.

Pure Python 3 standard library. Combines open documented JSON/RSS APIs in parallel
(Wikipedia EN/FR, Hacker News Algolia stories, GitHub Search, StackOverflow,
Google News RSS, MDN Web Docs, ArXiv, HuggingFace) plus optional SearXNG / Brave /
Tavily when configured via environment variables, then extracts compact readable
excerpts from the top pages for fast CPU LLM prompt evaluation.

CLI usage:
    python3 webui/search.py "Python 3.13 release features"
"""
from __future__ import annotations

import concurrent.futures
import html
import ipaddress
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from typing import Any

USER_AGENT = "qwen4-cpu-websearch/1.0 (+https://github.com/alexfrih/qwen4-cpu)"

STOPWORDS = {
    # English conversational + prompt-instruction words
    "a", "about", "an", "and", "answer", "any", "are", "as", "at", "be", "best",
    "brief", "briefly", "bullet", "bullets", "by", "can", "check", "citation",
    "citations", "cite", "concise", "could", "detail", "details", "do", "does",
    "english", "explain", "find", "for", "french", "from", "give", "help",
    "how", "i", "in", "into", "is", "it", "just", "know", "latest", "lines",
    "list", "main", "me", "my", "need", "new", "of", "on", "or", "please",
    "points", "quick", "quickly", "reply", "sentence", "sentences", "short",
    "show", "source", "sources", "summarize", "summary", "tell", "that", "the",
    "their", "this", "to", "verify", "want", "what", "when", "where", "which",
    "who", "why", "with", "words", "write", "you", "your",
    # French conversational + prompt-instruction words (accented & unaccented)
    "aide", "anglais", "au", "aux", "avec", "bref", "ce", "ces", "cette",
    "cherche", "chercher", "citation", "citations", "cite", "citer", "comment",
    "comparer", "concis", "court", "courte", "dans", "de", "depot", "dépôt",
    "dernier", "derniere", "dernière", "dernieres", "dernières", "des",
    "detail", "détail", "details", "détails", "dis", "dire", "donne", "donner",
    "du", "ecris", "écris", "ecrire", "écrire", "elle", "en", "est", "est-ce",
    "et", "explique", "expliquer", "fais", "faire", "francais", "français",
    "il", "infos", "info", "je", "juste", "la", "le", "les", "leur", "lignes",
    "liste", "mais", "me", "merci", "mes", "moi", "mon", "mots", "ne", "nos",
    "notre", "nouveau", "nouveaute", "nouveauté", "nouveautes", "nouveautés",
    "nouvelle", "nouvelles", "on", "ou", "où", "par", "parle", "parler", "pas",
    "peut", "peux", "peux-tu", "phrase", "phrases", "plus", "points", "pour",
    "pourquoi", "pouvez", "principale", "principales", "principaux", "qu",
    "que", "quel", "quelle", "quelles", "quels", "question", "qui", "quoi",
    "rapide", "rapidement", "recherche", "reponds", "réponds", "repondre",
    "répondre", "reponse", "réponse", "resume", "résume", "resumer", "résumer",
    "sa", "sais", "savoir", "se", "ses", "son", "sont", "source", "sources",
    "stp", "sur", "svp", "ta", "te", "tes", "ton", "tout", "trouve", "trouver",
    "tu", "un", "une", "verifie", "vérifie", "verifier", "vérifier", "veux",
    "voici", "vos", "votre", "voudrais", "vous", "accelere", "accélère",
    "fonctionne", "marche", "repository", "repo",
}

FRENCH_HINTS = {
    "avec", "comment", "pourquoi", "quel", "quelle", "quels", "prix", "france",
    "paris", "meilleur", "dernier", "derniere", "nouveau", "nouvelle", "fonctionne",
    "combien", "serveur", "gratuit", "depuis", "contre", "entre", "dans", "pour",
}

CODE_HINTS = {
    "python", "javascript", "typescript", "rust", "golang", "cpp", "c++", "bash",
    "linux", "docker", "git", "github", "api", "http", "css", "html", "sql",
    "react", "nextjs", "vite", "node", "bun", "llama", "gguf", "avx", "simd",
    "cuda", "llm", "moe", "qwen", "async", "asyncio", "regex", "error", "bug",
    "install", "release", "benchmark", "performance", "vps", "hetzner",
}

WEB_DEV_HINTS = {
    "css", "html", "dom", "fetch", "abortcontroller", "websocket", "canvas",
    "webgl", "javascript", "typescript", "browser", "cors", "aria", "mdn",
    "localstorage", "indexeddb", "promise", "event", "grid", "flexbox",
}

AI_HINTS = {
    "qwen", "llama", "deepseek", "mistral", "gemma", "claude", "openai", "gguf",
    "quantization", "moe", "deltanet", "mtp", "speculative", "huggingface",
    "transformer", "benchmark", "vllm", "sglang", "mlx", "mlx-lm",
}

PAPER_HINTS = {
    "paper", "arxiv", "theorem", "attention", "speculative", "quantization",
    "algorithm", "survey", "neural", "diffusion", "architecture", "transformer",
}


@dataclass
class SearchHit:
    title: str
    url: str
    domain: str
    source: str
    snippet: str
    excerpt: str = ""
    published: str = ""
    score: float = 0.0
    index: int = 0


KNOWN_TLDS = {
    "com", "org", "net", "io", "ai", "dev", "app", "co", "fr", "de", "uk", "eu",
    "studio", "tech", "cloud", "gg", "xyz", "me", "tv", "so", "site", "page",
    "store", "shop", "pro", "agency", "design", "digital", "media", "live",
    "info", "news", "tools", "run", "build", "work", "world", "space", "lab",
    "labs", "systems", "software", "network", "games", "game", "music", "art",
    "finance", "money", "capital", "ventures", "edu", "gov", "ca", "ch", "be",
    "nl", "es", "it", "jp", "kr", "au", "nz", "us", "in", "br", "se", "no",
    "fi", "dk", "pl", "cz", "at", "pt", "ie", "sg", "hk", "tw",
}

CODE_EXTS = {
    "py", "js", "ts", "tsx", "jsx", "mjs", "cjs", "c", "cc", "cpp", "cxx", "h",
    "hpp", "rs", "go", "java", "kt", "rb", "php", "sh", "bash", "zsh", "sql",
    "json", "jsonc", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "xml",
    "html", "htm", "css", "scss", "md", "txt", "csv", "tsv", "log", "pdf",
    "png", "jpg", "jpeg", "gif", "webp", "svg", "woff", "woff2", "ttf", "bin",
    "gguf", "safetensors", "pt", "onnx", "zip", "tar", "gz", "xz", "deb", "rpm",
}


class _ReadableTextExtractor(HTMLParser):
    """Lightweight HTML -> clean readable text + meta description extractor."""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form", "iframe"}
    BLOCK_TAGS = {"p", "h1", "h2", "h3", "h4", "li", "article", "section", "div", "tr", "pre", "blockquote", "br"}

    def __init__(self, max_chars: int = 2400):
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []
        self._len = 0
        self._max_chars = max_chars
        self.title = ""
        self.description = ""
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "meta":
            attr_map = {k.lower(): (v or "") for k, v in attrs}
            key = (attr_map.get("name") or attr_map.get("property") or "").lower()
            val = " ".join(attr_map.get("content", "").split()).strip()
            if val and key in ("description", "og:description", "twitter:description") and len(val) > len(self.description):
                self.description = val[:360]
            if val and key == "og:title" and not self.title:
                self.title = val[:160]
            return
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
        elif t == "title":
            self._in_title = True
        elif t in self.BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t == "title":
            self._in_title = False
        elif t in self.BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title and not self.title:
            cleaned = " ".join(data.split())
            if cleaned:
                self.title = cleaned[:160]
        if self._skip_depth > 0 or self._len >= self._max_chars:
            return
        text = " ".join(data.split())
        if len(text) < 2:
            return
        self._parts.append(text + " ")
        self._len += len(text) + 1

    def get_text(self, limit: int = 900) -> str:
        raw = "".join(self._parts)
        lines = []
        for line in raw.splitlines():
            s = " ".join(line.split()).strip()
            if len(s) >= 24:
                lines.append(s)
        joined = " ".join(lines) if lines else " ".join(raw.split())
        if self.description and self.description.lower() not in joined[:400].lower():
            joined = f"{self.description} {joined}" if joined else self.description
        if len(joined) > limit:
            cut = joined[:limit].rsplit(" ", 1)[0]
            return cut + "..."
        return joined


def _extract_bare_domains(text: str, existing_urls: list[str]) -> list[str]:
    """Detect bare domain mentions like 'example.studio' or 'hetzner.com/cloud' (excluding code filenames and emails)."""
    existing_hosts = {_domain_of(u).lower() for u in existing_urls}
    found: list[str] = []
    # Match domain.tld[/optional/path] not preceded or followed by @ (email) or /
    for m in re.finditer(r"(?<![@/\w-])([a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?(?:\.[a-zA-Z0-9-]{1,63})+)(/[a-zA-Z0-9._~:/?#\[\]@!$&'()*+,;=-]*)?(?![@\w])", text):
        raw_host = m.group(1)
        raw_tld = raw_host.rsplit(".", 1)[-1]
        if not raw_tld.islower():
            continue
        host = raw_host.lower()
        path = (m.group(2) or "").rstrip(".,;:!?)'\"")
        tld = raw_tld
        if tld in CODE_EXTS or tld not in KNOWN_TLDS:
            continue
        if host.removeprefix("www.") in existing_hosts:
            continue
        url = f"https://{host}{path}"
        if url not in found:
            found.append(url)
            existing_hosts.add(host.removeprefix("www."))
        if len(found) >= 2:
            break
    return found


def _domain_of(url: str) -> str:
    try:
        host = urllib.parse.urlparse(url).hostname or ""
        return host.removeprefix("www.")
    except Exception:
        return ""


def _clean_html_snippet(text: str, limit: int = 340) -> str:
    s = re.sub(r"<[^>]+>", " ", text or "")
    s = html.unescape(s)
    s = " ".join(s.split()).strip()
    if len(s) > limit:
        s = s[:limit].rsplit(" ", 1)[0] + "..."
    return s


def _detect_french(query: str) -> bool:
    if re.search(r"[éèêëàâäîïôöùûüçœæ]", query.lower()):
        return True
    words = set(re.findall(r"[a-zA-Z0-9_+-]+", query.lower()))
    return len(words & FRENCH_HINTS) >= 1


def _strip_instruction_noise(query: str) -> str:
    """Remove bracketed citations and trailing formatting-instruction sentences."""
    s = re.sub(r"\[\d+\]", " ", query)
    # Remove quantity+unit prompt instructions like "en 2 phrases", "in 3 bullets", "en 10 mots"
    s = re.sub(r"\b(?:en|in)\s+\d+\s+(?:phrases?|mots?|lignes?|points?|sentences?|words?|lines?|bullets?)\b", " ", s, flags=re.IGNORECASE)
    # Strip trailing sentence after '?' ONLY when it starts with a formatting instruction
    if "?" in s:
        before_q, after_q = s.split("?", 1)
        if len(before_q.strip()) >= 8 and re.match(
            r"^\s*(?:reponds?|réponds?|cite|resume|résume|fais|donne|answer|reply|summarize|explain|give|please)\b",
            after_q,
            flags=re.IGNORECASE,
        ):
            s = before_q
    return " ".join(s.split()).strip()


def _query_tokens(query: str) -> list[str]:
    cleaned = _strip_instruction_noise(query)
    raw = re.findall(r"[a-zA-Z0-9_./+-àâäéèêëîïôöùûüç]{2,}", cleaned.lower())
    out = []
    for tok in raw:
        t = tok.strip("./+-?!,;:")
        if len(t) >= 2 and t not in STOPWORDS:
            out.append(t)
    return out or [w.lower() for w in cleaned.split() if len(w) >= 2]


def _distill_query(query: str, max_terms: int = 5) -> str:
    """Distill a conversational prompt into a high-recall keyword query."""
    toks = _query_tokens(query)
    seen: set[str] = set()
    kept: list[str] = []
    for t in toks:
        if t not in seen:
            seen.add(t)
            kept.append(t)
        if len(kept) >= max_terms:
            break
    return " ".join(kept) if kept else query


def _core_fallback_query(query: str, max_terms: int = 2) -> str:
    """Extract the highest-signal entities/versions/identifiers for zero-hit backoff."""
    cleaned = _strip_instruction_noise(query)
    raw = re.findall(r"[A-Za-z0-9_./+-àâäéèêëîïôöùûüç]{2,}", cleaned)
    scored: list[tuple[float, str]] = []
    seen: set[str] = set()
    for w in raw:
        t = w.strip("./+-?!,;:")
        low = t.lower()
        if len(t) < 2 or low in STOPWORDS or low in seen or low == "github":
            continue
        seen.add(low)
        weight = 1.0
        if any(c.isupper() for c in t):
            weight += 1.8  # Proper noun / brand / tech name
        if any(c.isdigit() for c in t):
            weight += 2.2  # Version number (11, 18, 21, 3.13, 2026)
        if "_" in t or "." in t:
            weight += 3.0  # Exact code identifier (ik_llama.cpp, llama.cpp)
        weight += min(len(t), 12) * 0.1
        scored.append((weight, t))
    scored.sort(key=lambda x: x[0], reverse=True)
    return " ".join(t for _, t in scored[:max_terms]) or _distill_query(query, max_terms=max_terms)


def _is_safe_public_url(url: str) -> bool:
    """Block SSRF against loopback, private, link-local, or non-HTTP(S) URLs."""
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False
        host = parsed.hostname
        if not host or host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
            return False
        if host.endswith(".local") or host.endswith(".internal"):
            return False
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
        if not infos:
            return False
        for info in infos:
            ip = ipaddress.ip_address(info[4][0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
                return False
        return True
    except Exception:
        return False


def _http_get(url: str, timeout: float = 4.0, max_bytes: int = 160_000, headers: dict[str, str] | None = None) -> tuple[str, str]:
    hdrs = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9,fr;q=0.8"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, headers=hdrs)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        ctype = resp.headers.get("Content-Type", "")
        raw = resp.read(max_bytes)
        return raw.decode("utf-8", errors="ignore"), f"{ctype}|{final_url}"


def _fetch_page_excerpt(url: str, timeout: float = 2.6, limit: int = 850) -> tuple[str, str]:
    """Fetch a public web page safely and extract concise readable content."""
    if not _is_safe_public_url(url):
        return "", ""
    # Skip Google News opaque redirect wrappers & PDF binaries
    dom = _domain_of(url)
    if dom in ("news.google.com",) or url.lower().endswith((".pdf", ".zip", ".tar.gz", ".png", ".jpg")):
        return "", ""
    try:
        body, meta = _http_get(url, timeout=timeout, max_bytes=140_000)
        ctype = meta.split("|", 1)[0].lower()
        if "html" not in ctype and "text/plain" not in ctype and "xml" not in ctype:
            return "", ""
        low = body[:8000].lower()
        if any(marker in low for marker in ("cf-challenge", "turnstile", "captcha", "access denied", "enable javascript")):
            return "", ""
        parser = _ReadableTextExtractor(max_chars=2600)
        parser.feed(body)
        return parser.title, parser.get_text(limit=limit)
    except Exception:
        return "", ""


# ---------------------------------------------------------------------------
# Individual Zero-CAPTCHA Search Providers
# ---------------------------------------------------------------------------

def _search_searxng(query: str, base_url: str, limit: int = 6) -> list[SearchHit]:
    url = f"{base_url.rstrip('/')}/search?q={urllib.parse.quote(query)}&format=json&safesearch=0"
    body, _ = _http_get(url, timeout=4.5, headers={"Accept": "application/json"})
    data = json.loads(body)
    hits: list[SearchHit] = []
    for item in data.get("results", [])[:limit]:
        link = item.get("url") or ""
        if not link:
            continue
        hits.append(SearchHit(
            title=_clean_html_snippet(item.get("title") or link, 140),
            url=link,
            domain=_domain_of(link),
            source="SearXNG",
            snippet=_clean_html_snippet(item.get("content") or "", 340),
            published=str(item.get("publishedDate") or "")[:10],
            score=1.35,
        ))
    return hits


def _search_brave(query: str, api_key: str, limit: int = 6) -> list[SearchHit]:
    url = f"https://api.search.brave.com/res/v1/web/search?q={urllib.parse.quote(query)}&count={limit}"
    body, _ = _http_get(url, timeout=4.0, headers={"Accept": "application/json", "X-Subscription-Token": api_key})
    data = json.loads(body)
    hits: list[SearchHit] = []
    for item in data.get("web", {}).get("results", [])[:limit]:
        link = item.get("url") or ""
        if not link:
            continue
        hits.append(SearchHit(
            title=_clean_html_snippet(item.get("title") or link, 140),
            url=link,
            domain=_domain_of(link),
            source="Brave",
            snippet=_clean_html_snippet(item.get("description") or "", 340),
            published=str(item.get("age") or "")[:16],
            score=1.40,
        ))
    return hits


def _search_tavily(query: str, api_key: str, limit: int = 6) -> list[SearchHit]:
    payload = json.dumps({"api_key": api_key, "query": query, "max_results": limit, "search_depth": "basic"}).encode()
    req = urllib.request.Request(
        "https://api.tavily.com/search",
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        data = json.loads(resp.read(160_000).decode("utf-8", "ignore"))
    hits: list[SearchHit] = []
    for item in data.get("results", [])[:limit]:
        link = item.get("url") or ""
        if not link:
            continue
        hits.append(SearchHit(
            title=_clean_html_snippet(item.get("title") or link, 140),
            url=link,
            domain=_domain_of(link),
            source="Tavily",
            snippet=_clean_html_snippet(item.get("content") or "", 360),
            score=1.45,
        ))
    return hits


def _search_ddg_instant(query: str) -> list[SearchHit]:
    """Official DuckDuckGo Instant Answer JSON API (zero-key, encyclopedic/brand summaries)."""
    url = f"https://api.duckduckgo.com/?q={urllib.parse.quote(query)}&format=json&no_html=1&skip_disambig=1"
    body, _ = _http_get(url, timeout=3.2, headers={"Accept": "application/json"})
    data = json.loads(body)
    hits: list[SearchHit] = []
    abstract = (data.get("AbstractText") or "").strip()
    abs_url = (data.get("AbstractURL") or "").strip()
    heading = (data.get("Heading") or query).strip()
    if abstract and abs_url:
        hits.append(SearchHit(
            title=f"{heading} ({data.get('AbstractSource') or _domain_of(abs_url)})",
            url=abs_url,
            domain=_domain_of(abs_url),
            source="Instant Answer",
            snippet=_clean_html_snippet(abstract, 340),
            excerpt=abstract[:700],
            score=1.18,
        ))
    for topic in (data.get("RelatedTopics") or [])[:3]:
        if not isinstance(topic, dict):
            continue
        t_url = (topic.get("FirstURL") or "").strip()
        t_txt = (topic.get("Text") or "").strip()
        if t_url and t_txt:
            hits.append(SearchHit(
                title=t_txt.split(" - ", 1)[0][:110],
                url=t_url,
                domain=_domain_of(t_url),
                source="Instant Answer",
                snippet=_clean_html_snippet(t_txt, 280),
                score=0.85,
            ))
    return hits


def _search_wikipedia(query: str, lang: str = "en", limit: int = 3) -> list[SearchHit]:
    q = urllib.parse.quote(query)
    url = (
        f"https://{lang}.wikipedia.org/w/api.php"
        f"?action=query&generator=search&gsrsearch={q}&gsrlimit={limit}"
        f"&prop=extracts|info&exintro=1&explaintext=1&exchars=520&inprop=url&format=json"
    )
    body, _ = _http_get(url, timeout=3.8, headers={"Accept": "application/json"})
    pages = json.loads(body).get("query", {}).get("pages", {})
    hits: list[SearchHit] = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 99)):
        link = page.get("fullurl") or ""
        title = page.get("title") or ""
        extract = " ".join((page.get("extract") or "").split())
        if not link or not extract:
            continue
        hits.append(SearchHit(
            title=f"{title} - Wikipedia ({lang.upper()})",
            url=link,
            domain=f"{lang}.wikipedia.org",
            source=f"Wikipedia {lang.upper()}",
            snippet=_clean_html_snippet(extract, 320),
            excerpt=extract[:780],
            score=1.05,
        ))
    return hits


def _search_hn(query: str, limit: int = 4) -> list[SearchHit]:
    def _fetch(q_str: str) -> list[dict[str, Any]]:
        url = f"https://hn.algolia.com/api/v1/search?tags=story&hitsPerPage={limit}&query={urllib.parse.quote(q_str)}"
        body, _ = _http_get(url, timeout=3.8, headers={"Accept": "application/json"})
        return json.loads(body).get("hits", [])

    raw_hits = _fetch(query)
    if not raw_hits:
        short_toks = _query_tokens(query)[:3]
        if len(short_toks) >= 2 and " ".join(short_toks) != query.lower():
            raw_hits = _fetch(" ".join(short_toks))

    hits: list[SearchHit] = []
    for h in raw_hits:
        title = (h.get("title") or "").strip()
        oid = h.get("objectID") or ""
        link = (h.get("url") or "").strip() or (f"https://news.ycombinator.com/item?id={oid}" if oid else "")
        if not title or not link:
            continue
        pts = h.get("points") or 0
        comms = h.get("num_comments") or 0
        date = str(h.get("created_at") or "")[:10]
        story_text = _clean_html_snippet(h.get("story_text") or "", 260)
        snip = story_text or f"Hacker News ({pts} pts, {comms} comments, {date})."
        doc_bonus = 0.45 if any(d in link for d in ("docs.", "github.com", "blog.", "official", "release", "whatsnew")) else 0.0
        hits.append(SearchHit(
            title=title,
            url=link,
            domain=_domain_of(link),
            source="Hacker News",
            snippet=snip,
            published=date,
            score=1.15 + doc_bonus + min(pts, 400) / 800.0,
        ))
    return hits


def _search_github(query: str, limit: int = 3) -> list[SearchHit]:
    gh_q = " ".join(w for w in query.split() if w.lower() != "github").strip() or query
    url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(gh_q)}&per_page={limit}"
    body, _ = _http_get(url, timeout=3.8, headers={"Accept": "application/vnd.github+json"})
    hits: list[SearchHit] = []
    for item in json.loads(body).get("items", []):
        link = item.get("html_url") or ""
        name = item.get("full_name") or ""
        if not link or not name:
            continue
        stars = item.get("stargazers_count") or 0
        lang = item.get("language") or ""
        desc = (item.get("description") or "No description.").strip()
        updated = str(item.get("pushed_at") or "")[:10]
        meta = f"{stars:,} stars" + (f" · {lang}" if lang else "") + (f" · updated {updated}" if updated else "")
        hits.append(SearchHit(
            title=f"{name} (GitHub)",
            url=link,
            domain="github.com",
            source="GitHub",
            snippet=f"{desc} ({meta})",
            published=updated,
            score=1.10,
        ))
    return hits


def _search_stackoverflow(query: str, limit: int = 3) -> list[SearchHit]:
    url = (
        "https://api.stackexchange.com/2.3/search/advanced"
        f"?order=desc&sort=relevance&site=stackoverflow&pagesize={limit}&q={urllib.parse.quote(query)}"
    )
    body, _ = _http_get(url, timeout=3.8, headers={"Accept": "application/json"})
    hits: list[SearchHit] = []
    for item in json.loads(body).get("items", []):
        link = item.get("link") or ""
        title = html.unescape(item.get("title") or "")
        if not link or not title:
            continue
        ans = item.get("answer_count") or 0
        score = item.get("score") or 0
        tags = ", ".join((item.get("tags") or [])[:4])
        solved = "answered" if item.get("is_answered") else "open"
        hits.append(SearchHit(
            title=title,
            url=link,
            domain="stackoverflow.com",
            source="StackOverflow",
            snippet=f"StackOverflow ({solved}, {ans} answers, score {score}; tags: {tags}).",
            score=0.72,
        ))
    return hits


def _search_gnews(query: str, is_fr: bool, limit: int = 4) -> list[SearchHit]:
    locale = "hl=fr&gl=FR&ceid=FR:fr" if is_fr else "hl=en-US&gl=US&ceid=US:en"
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&{locale}"
    body, _ = _http_get(url, timeout=3.8)
    root = ET.fromstring(body)
    hits: list[SearchHit] = []
    for item in root.findall(".//item")[:limit]:
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()[:16]
        src_el = item.find("source")
        src_name = (src_el.text or "").strip() if src_el is not None else "Google News"
        desc = _clean_html_snippet(item.findtext("description") or "", 240)
        if not title or not link:
            continue
        hits.append(SearchHit(
            title=title,
            url=link,
            domain=src_name or "news.google.com",
            source="News",
            snippet=desc if desc and desc.lower() != title.lower() else f"Published by {src_name} ({pub}).",
            published=pub,
            score=0.88,
        ))
    return hits


def _search_mdn(query: str, limit: int = 3) -> list[SearchHit]:
    url = f"https://developer.mozilla.org/api/v1/search?q={urllib.parse.quote(query)}&size={limit}"
    body, _ = _http_get(url, timeout=3.5, headers={"Accept": "application/json"})
    hits: list[SearchHit] = []
    for doc in json.loads(body).get("documents", [])[:limit]:
        path = doc.get("mdn_url") or ""
        if not path:
            continue
        hits.append(SearchHit(
            title=f"{doc.get('title', 'MDN Doc')} - MDN",
            url=f"https://developer.mozilla.org{path}",
            domain="developer.mozilla.org",
            source="MDN",
            snippet=_clean_html_snippet(doc.get("summary") or "", 300),
            score=1.15,
        ))
    return hits


def _search_huggingface(query: str, limit: int = 3) -> list[SearchHit]:
    url = f"https://huggingface.co/api/models?search={urllib.parse.quote(query)}&sort=downloads&direction=-1&limit={limit}"
    body, _ = _http_get(url, timeout=3.5, headers={"Accept": "application/json"})
    hits: list[SearchHit] = []
    for m in json.loads(body)[:limit]:
        mid = m.get("id") or ""
        if not mid:
            continue
        dl = m.get("downloads") or 0
        likes = m.get("likes") or 0
        pipe = m.get("pipeline_tag") or "model"
        hits.append(SearchHit(
            title=f"{mid} (Hugging Face)",
            url=f"https://huggingface.co/{mid}",
            domain="huggingface.co",
            source="HuggingFace",
            snippet=f"Hugging Face {pipe} model · {dl:,} downloads · {likes:,} likes.",
            score=1.12,
        ))
    return hits


def _search_arxiv(query: str, limit: int = 3) -> list[SearchHit]:
    url = f"https://export.arxiv.org/api/query?search_query=all:{urllib.parse.quote(query)}&max_results={limit}"
    body, _ = _http_get(url, timeout=4.0)
    root = ET.fromstring(body)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    hits: list[SearchHit] = []
    for entry in root.findall("a:entry", ns)[:limit]:
        title = " ".join((entry.findtext("a:title", "", ns)).split())
        link = (entry.findtext("a:id", "", ns)).strip()
        summary = " ".join((entry.findtext("a:summary", "", ns)).split())
        pub = (entry.findtext("a:published", "", ns))[:10]
        if not title or not link:
            continue
        hits.append(SearchHit(
            title=f"{title} (arXiv)",
            url=link,
            domain="arxiv.org",
            source="arXiv",
            snippet=_clean_html_snippet(summary, 320),
            excerpt=summary[:760],
            published=pub,
            score=1.08,
        ))
    return hits


def _rank_hits(hits: list[SearchHit], tokens: list[str]) -> list[SearchHit]:
    """Score by query term overlap + provider weight and deduplicate by URL."""
    seen: set[str] = set()
    ranked: list[SearchHit] = []
    for h in hits:
        norm_url = h.url.rstrip("/").lower()
        if not norm_url or norm_url in seen:
            continue
        seen.add(norm_url)
        t_low = h.title.lower()
        u_low = h.url.lower()
        s_low = (h.snippet + " " + h.excerpt).lower()
        overlap = 0.0
        matched = 0
        for tok in tokens:
            hit_here = False
            if tok in t_low:
                overlap += 3.0
                hit_here = True
            if tok in u_low:
                overlap += 1.4
                hit_here = True
            if tok in s_low:
                overlap += 1.2
                hit_here = True
            if hit_here:
                matched += 1
        coverage = matched / max(len(tokens), 1)
        # Penalize zero-overlap noise strongly
        if matched == 0 and h.source not in ("Direct URL", "SearXNG", "Brave", "Tavily"):
            continue
        h.score = round(h.score + overlap + coverage * 2.5, 3)
        ranked.append(h)
    ranked.sort(key=lambda x: x.score, reverse=True)
    return ranked


SITE_CRAWL_HINTS = {
    "parcours", "parcourir", "explore", "explorer", "visite", "visiter",
    "navigue", "naviguer", "browse", "crawl", "scrape", "site", "page", "pages",
    "tarif", "tarifs", "prix", "pricing", "price", "prices", "portfolio",
    "work", "works", "projet", "projets", "project", "projects", "service",
    "services", "about", "contact", "equipe", "équipe", "team", "clients",
    "client", "offre", "offres", "dedans", "dessus", "contenu", "details",
    "détails", "plus", "approfondis", "creuse",
}

FOLLOWUP_PRONOUNS = {
    "il", "ils", "elle", "elles", "son", "sa", "ses", "leur", "leurs", "ce",
    "cet", "cette", "ces", "ca", "ça", "cela", "dessus", "dedans", "y", "en",
    "it", "its", "they", "them", "their", "this", "that", "these", "those",
    "there", "more", "else", "other", "same",
}

NON_HTML_EXTS = (
    ".css", ".js", ".mjs", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg",
    ".ico", ".woff", ".woff2", ".ttf", ".eot", ".mp4", ".webm", ".mp3", ".wav",
    ".pdf", ".zip", ".tar", ".gz", ".xml", ".json", ".txt", ".rss", ".atom",
)

LOW_PRIORITY_PATHS = ("privacy", "terms", "legal", "cookie", "cookies", "gdpr", "mentions-legales", "login", "signin", "signup")
HIGH_PRIORITY_PATHS = ("pricing", "tarif", "work", "portfolio", "project", "projet", "service", "about", "studio", "product", "feature", "contact", "docs", "blog")


def _crawl_site_pages(base_url: str, query: str, is_fr: bool, max_pages: int = 6) -> list[SearchHit]:
    """Safely discover and fetch key internal pages of a site in parallel."""
    if not _is_safe_public_url(base_url):
        return []
    parsed_base = urllib.parse.urlparse(base_url)
    origin = f"{parsed_base.scheme}://{parsed_base.netloc}"
    base_host = (parsed_base.hostname or "").lower().removeprefix("www.")

    try:
        home_html, _ = _http_get(base_url, timeout=3.5, max_bytes=220_000)
    except Exception:
        return []

    home_parser = _ReadableTextExtractor(max_chars=2600)
    try:
        home_parser.feed(home_html)
    except Exception:
        pass

    # Discover internal links from landing page HTML (+ optional sitemap.xml)
    raw_links: list[str] = []
    for href in re.findall(r'href=["\']([^"\'#]+)["\']', home_html, re.IGNORECASE):
        full = urllib.parse.urljoin(base_url, href.strip())
        raw_links.append(full)

    if len(raw_links) < 6:
        try:
            sm_body, _ = _http_get(f"{origin}/sitemap.xml", timeout=1.8, max_bytes=120_000)
            raw_links.extend(re.findall(r"<loc>\s*([^<\s]+)\s*</loc>", sm_body))
        except Exception:
            pass

    q_toks = set(_query_tokens(query))
    # Map simple FR->EN path hints so "tarifs"/"projets" prioritize /pricing, /work
    if q_toks & {"tarif", "tarifs", "prix"}:
        q_toks.update({"pricing", "price", "plans"})
    if q_toks & {"projet", "projets", "portfolio", "realisations", "réalisations"}:
        q_toks.update({"work", "projects", "cases"})
    if q_toks & {"equipe", "équipe", "propos"}:
        q_toks.update({"about", "team", "studio"})

    candidates: dict[str, tuple[float, str]] = {}
    base_norm = f"{origin}{parsed_base.path.rstrip('/') or '/'}"

    for link in raw_links:
        p = urllib.parse.urlparse(link)
        if p.scheme not in ("http", "https"):
            continue
        host = (p.hostname or "").lower().removeprefix("www.")
        if host != base_host:
            continue
        path_low = (p.path or "/").lower()
        if any(path_low.endswith(ext) for ext in NON_HTML_EXTS):
            continue
        norm = f"{p.scheme}://{p.netloc}{p.path.rstrip('/') or '/'}"
        if norm == base_norm:
            continue

        # Canonical slug ignoring /en/ or /fr/ prefix so we don't crawl duplicate translations
        canon = re.sub(r"^/(?:en|fr|de|es)(?=/|$)", "", path_low).rstrip("/") or "/"
        score = 1.0
        if is_fr and (path_low == "/fr" or path_low.startswith("/fr/")):
            score += 0.6
        elif not is_fr and (path_low == "/en" or path_low.startswith("/en/")):
            score += 0.4
        if any(bad in path_low for bad in LOW_PRIORITY_PATHS):
            if not any(bad in q_toks for bad in LOW_PRIORITY_PATHS):
                score -= 2.5
        if any(good in path_low for good in HIGH_PRIORITY_PATHS):
            score += 1.8
        for qt in q_toks:
            if len(qt) >= 3 and qt in path_low:
                score += 3.5
        depth = len([seg for seg in canon.split("/") if seg])
        if depth == 1:
            score += 0.9
        elif depth == 2:
            score += 0.3

        prev = candidates.get(canon)
        if prev is None or score > prev[0]:
            candidates[canon] = (score, norm)

    ordered = [url for _, url in sorted(candidates.values(), key=lambda x: x[0], reverse=True) if _ > 0][: max(1, max_pages - 1)]

    hits: list[SearchHit] = []
    home_text = home_parser.get_text(limit=720)
    if home_text:
        hits.append(SearchHit(
            title=home_parser.title or base_host,
            url=base_norm,
            domain=base_host,
            source="Site Crawl",
            snippet=home_text[:300],
            excerpt=home_text,
            score=6.0,
        ))

    if ordered:
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
            futs = {pool.submit(_fetch_page_excerpt, u, 2.8, 700): u for u in ordered}
            for fut, u in futs.items():
                try:
                    title, text = fut.result(timeout=3.4)
                    if text:
                        path_label = urllib.parse.urlparse(u).path or "/"
                        hits.append(SearchHit(
                            title=title or f"{base_host}{path_label}",
                            url=u,
                            domain=base_host,
                            source="Site Crawl",
                            snippet=text[:300],
                            excerpt=text,
                            score=5.0,
                        ))
                except Exception:
                    pass

    return hits[:max_pages]


def _contextualize_query(
    query: str,
    history: list[dict[str, Any]] | None,
    active_urls: list[str] | None,
) -> tuple[str, str | None]:
    """Resolve conversational follow-ups using recent thread history & active sites.

    Returns (effective_query, site_to_crawl_or_None).
    """
    q_low = query.lower()
    words = set(re.findall(r"[a-zA-Z0-9_.-àâäéèêëîïôöùûüç]+", q_low))
    explicit_urls = re.findall(r"https?://[^\s<>\"')]+", query)
    bare_urls = _extract_bare_domains(re.sub(r"https?://[^\s<>\"')]+", "", query), explicit_urls)
    current_urls = explicit_urls + bare_urls

    # Identify active site from current query or previous turns in this conversation
    AGGREGATOR_HOSTS = {
        "wikipedia.org", "en.wikipedia.org", "fr.wikipedia.org", "news.google.com",
        "news.ycombinator.com", "stackoverflow.com", "github.com", "huggingface.co",
        "arxiv.org", "developer.mozilla.org", "reddit.com", "youtube.com",
    }
    prior_sites: list[str] = []
    for u in (active_urls or []):
        if isinstance(u, str) and u.startswith(("http://", "https://")):
            dom = _domain_of(u).lower()
            if dom and dom not in AGGREGATOR_HOSTS:
                prior_sites.append(u)
    if not prior_sites and history:
        for msg in reversed(history[-6:]):
            txt = str(msg.get("content") or "")
            h_urls = re.findall(r"https?://[^\s<>\"')]+", txt)
            h_bare = _extract_bare_domains(txt, h_urls)
            for u in h_urls + h_bare:
                if _domain_of(u).lower() not in AGGREGATOR_HOSTS:
                    prior_sites.append(u)
            if prior_sites:
                break

    wants_crawl = bool(words & SITE_CRAWL_HINTS)
    # Case 1: User asks to browse/explore a site explicitly mentioned now OR discussed in prior turns
    if current_urls and wants_crawl:
        return query, current_urls[0]
    if not current_urls and prior_sites and (wants_crawl or (words & FOLLOWUP_PRONOUNS and len(words) <= 8)):
        return query, prior_sites[0]

    # Case 2: Conversational follow-up on a general topic (e.g., "et leurs prix ?" after "Hetzner VPS")
    if not current_urls and history:
        distilled = _query_tokens(query)
        starts_followup = bool(re.match(r"^(?:et|and|mais|but|quoi|what about|et pour|ok et|du coup)\b", q_low))
        has_pronoun = bool(words & FOLLOWUP_PRONOUNS)
        if starts_followup or has_pronoun or len(distilled) <= 2:
            for msg in reversed(history[-6:]):
                if msg.get("role") != "user":
                    continue
                prev_txt = str(msg.get("content") or "").strip()
                if not prev_txt or prev_txt.lower() == q_low:
                    continue
                prev_core = _core_fallback_query(prev_txt, max_terms=2)
                if prev_core and prev_core.lower() not in q_low:
                    return f"{prev_core} {query}", None
                break

    return query, None


def web_search(
    query: str,
    *,
    max_results: int = 6,
    fetch_pages: bool = True,
    history: list[dict[str, Any]] | None = None,
    active_urls: list[str] | None = None,
    searxng_url: str | None = None,
    brave_api_key: str | None = None,
    tavily_api_key: str | None = None,
) -> dict[str, Any]:
    """Run local parallel meta-search or site crawl and return ranked, grounded citations."""
    t0 = time.monotonic()
    q = " ".join((query or "").split()).strip()
    if not q:
        return {"query": "", "elapsed_ms": 0, "providers": [], "results": [], "context": ""}

    eff_q, crawl_target = _contextualize_query(q, history, active_urls)
    is_fr = _detect_french(q)

    # Fast dedicated same-origin multi-page site crawl when user asks to browse a discussed site
    if crawl_target:
        crawled = _crawl_site_pages(crawl_target, q, is_fr=is_fr, max_pages=max_results)
        if crawled:
            for idx, h in enumerate(crawled, start=1):
                h.index = idx
            dom = _domain_of(crawl_target)
            ctx_lines = [
                f"Local Site Crawl Results for: {dom} (request: \"{q}\")",
                "These pages were freshly fetched directly from the website. Analyze their real content thoroughly and cite pages inline as [1], [2], etc. Answer in the user's language.",
                "",
            ]
            for h in crawled:
                body_txt = (h.excerpt or h.snippet)[:680]
                ctx_lines.append(f"[{h.index}] {h.title} ({h.url})")
                ctx_lines.append(f"Content: {body_txt}")
                ctx_lines.append("")
            return {
                "query": f"site:{dom}",
                "elapsed_ms": int((time.monotonic() - t0) * 1000),
                "providers": ["Site Crawl"],
                "results": [asdict(h) for h in crawled],
                "context": "\n".join(ctx_lines).strip(),
            }

    # Direct URL extraction (both explicit https://... and bare domains like example.studio)
    direct_urls = re.findall(r"https?://[^\s<>\"')]+", eff_q)[:2]
    clean_without_http = re.sub(r"https?://[^\s<>\"')]+", "", eff_q).strip()
    bare_urls = _extract_bare_domains(clean_without_http, direct_urls)
    direct_urls = (direct_urls + bare_urls)[:2]
    clean_q = clean_without_http or eff_q
    search_q = _distill_query(clean_q, max_terms=5)

    is_fr = _detect_french(clean_q)
    tokens = _query_tokens(clean_q)
    tok_set = set(tokens)

    searx = (searxng_url or os.environ.get("SEARXNG_URL") or "").strip()
    brave = (brave_api_key or os.environ.get("BRAVE_API_KEY") or "").strip()
    tavily = (tavily_api_key or os.environ.get("TAVILY_API_KEY") or "").strip()

    def _run_federated(q_term: str, include_direct: bool) -> tuple[list[SearchHit], list[str]]:
        tasks: dict[str, Any] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            if include_direct:
                for u in direct_urls:
                    tasks[f"Direct URL ({_domain_of(u)})"] = pool.submit(_fetch_page_excerpt, u, 3.2, 1200)

            if searx:
                tasks["SearXNG"] = pool.submit(_search_searxng, q_term, searx, max_results)
            if brave:
                tasks["Brave"] = pool.submit(_search_brave, q_term, brave, max_results)
            if tavily:
                tasks["Tavily"] = pool.submit(_search_tavily, q_term, tavily, max_results)

            # Always-on zero-key providers
            tasks["Instant Answer"] = pool.submit(_search_ddg_instant, q_term)
            tasks["Wikipedia EN"] = pool.submit(_search_wikipedia, q_term, "en", 3)
            tasks["Wikipedia FR"] = pool.submit(_search_wikipedia, q_term, "fr", 2)
            tasks["Hacker News"] = pool.submit(_search_hn, q_term, 4)
            tasks["News"] = pool.submit(_search_gnews, q_term, is_fr, 4)

            if tok_set & CODE_HINTS or "_" in q_term or "." in q_term:
                tasks["GitHub"] = pool.submit(_search_github, q_term, 3)
                tasks["StackOverflow"] = pool.submit(_search_stackoverflow, q_term, 3)
            if tok_set & WEB_DEV_HINTS:
                tasks["MDN"] = pool.submit(_search_mdn, q_term, 3)
            if tok_set & AI_HINTS:
                tasks["HuggingFace"] = pool.submit(_search_huggingface, q_term, 3)
            if tok_set & PAPER_HINTS:
                tasks["arXiv"] = pool.submit(_search_arxiv, q_term, 3)

            hits_out: list[SearchHit] = []
            provs_out: list[str] = []

            if include_direct:
                for u in direct_urls:
                    key = f"Direct URL ({_domain_of(u)})"
                    try:
                        title, text = tasks.pop(key).result(timeout=4.0)
                        if text:
                            provs_out.append("Direct URL")
                            hits_out.append(SearchHit(
                                title=title or _domain_of(u),
                                url=u,
                                domain=_domain_of(u),
                                source="Direct URL",
                                snippet=text[:300],
                                excerpt=text,
                                score=5.0,
                            ))
                    except Exception:
                        pass

            for pname, fut in tasks.items():
                try:
                    res = fut.result(timeout=4.5)
                    if res:
                        provs_out.append(pname)
                        hits_out.extend(res)
                except Exception:
                    pass
            return hits_out, provs_out

    all_hits, active_providers = _run_federated(search_q, include_direct=True)
    ranked = _rank_hits(all_hits, tokens)[:max_results]

    # Automatic high-signal entity fallback (bounded to 6s total elapsed budget) if < 2 hits
    used_query = search_q
    for k in (2, 1):
        if len(ranked) >= 2 or (time.monotonic() - t0) > 6.0:
            break
        fallback_q = _core_fallback_query(clean_q, max_terms=k)
        if fallback_q and fallback_q.lower() != used_query.lower():
            fb_hits, fb_provs = _run_federated(fallback_q, include_direct=False)
            if fb_hits:
                all_hits.extend(fb_hits)
                active_providers.extend(fb_provs)
                fb_tokens = _query_tokens(fallback_q) or tokens
                ranked = _rank_hits(all_hits, fb_tokens)[:max_results]
                used_query = fallback_q

    # Parallel live page reader on top 3 external web hits that don't yet have full excerpts
    if fetch_pages and ranked:
        to_fetch = [h for h in ranked if not h.excerpt and h.domain not in ("news.google.com", "github.com", "stackoverflow.com")][:3]
        if to_fetch:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                futs = {pool.submit(_fetch_page_excerpt, h.url, 2.5, 450): h for h in to_fetch}
                for fut, h in futs.items():
                    try:
                        _, excerpt = fut.result(timeout=3.0)
                        if excerpt and len(excerpt) > len(h.snippet):
                            h.excerpt = excerpt
                    except Exception:
                        pass

    for idx, h in enumerate(ranked, start=1):
        h.index = idx

    # Compact grounded context block (~450-650 tokens max, fast even on pure-CPU prompt eval)
    ctx_lines = [
        f"Local Web Search Results for: \"{clean_q}\"",
        "Use these verified sources to answer accurately. Cite sources inline as [1], [2], etc. Answer in the user's language.",
        "",
    ]
    for h in ranked:
        cap = 850 if h.source == "Direct URL" else 420
        body_txt = (h.excerpt or h.snippet)[:cap]
        pub_tag = f" ({h.published})" if h.published else ""
        ctx_lines.append(f"[{h.index}] {h.title}{pub_tag} ({h.url})")
        ctx_lines.append(f"Summary: {body_txt}")
        ctx_lines.append("")

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    return {
        "query": used_query,
        "elapsed_ms": elapsed_ms,
        "providers": sorted(set(active_providers)),
        "results": [asdict(h) for h in ranked],
        "context": "\n".join(ctx_lines).strip() if ranked else "",
    }


def available_provider_summary() -> list[str]:
    out = []
    if os.environ.get("SEARXNG_URL"):
        out.append("SearXNG (local)")
    if os.environ.get("BRAVE_API_KEY"):
        out.append("Brave API")
    if os.environ.get("TAVILY_API_KEY"):
        out.append("Tavily API")
    out.extend(["Wikipedia EN/FR", "Hacker News", "GitHub", "StackOverflow", "Google News", "MDN", "HuggingFace", "arXiv"])
    return out


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Python 3.13 release features"
    out = web_search(q)
    print(json.dumps({k: v for k, v in out.items() if k != "context"}, indent=2, ensure_ascii=False))

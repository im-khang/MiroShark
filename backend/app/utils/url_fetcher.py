"""
URL fetching and text extraction utility for MiroShark document ingestion.

Primary path: ask the configured web-search LLM (WEB_SEARCH_MODEL, e.g.
`google/gemini-3-flash-preview:online`) to read the URL and return the main readable
content. This bypasses brittle HTML parsing and handles JS-heavy pages
that a static parser can't. The model MUST have web access — use an
`:online` variant on OpenRouter for any model without native browsing,
otherwise it'll reject URLs dated past its training cutoff.

SSRF protection: host + resolved-IP validation is still applied so a
malicious URL can't coerce the model into fetching an internal address.
"""

import json
import re
import socket
import ipaddress
import html
from html.parser import HTMLParser
from urllib.parse import urlparse

from ..config import Config
from ..utils.llm_client import create_llm_client
from ..utils.logger import get_logger

logger = get_logger("miroshark.url_fetcher")


class _ReadableHTMLParser(HTMLParser):
    """Tiny stdlib-only readable-text extractor.

    MiroShark's primary URL path uses an LLM with web access, but local routers
    often cannot fetch arbitrary URLs. This parser is deliberately simple and
    dependency-free so URL ingestion still works for normal article pages.
    """
    _SKIP_TAGS = {"script", "style", "noscript", "svg", "canvas", "nav", "footer", "header"}
    _BLOCK_TAGS = {"p", "div", "section", "article", "br", "li", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self) -> None:
        super().__init__()
        self.title = ""
        self._in_title = False
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag, attrs):  # noqa: ANN001
        tag = tag.lower()
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):  # noqa: ANN001
        tag = tag.lower()
        if tag in self._SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._in_title = False
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):  # noqa: ANN001
        if self._skip_depth:
            return
        text = html.unescape(data).strip()
        if not text:
            return
        if self._in_title:
            self.title = (self.title + " " + text).strip()
            return
        self._parts.append(text)
        self._parts.append(" ")

    def readable_text(self) -> str:
        text = "".join(self._parts)
        text = re.sub(r'[ \t\r\f\v]+', ' ', text)
        text = re.sub(r'\n\s*\n+', '\n\n', text)
        return text.strip()


def _fetch_url_text_native(url: str, timeout: int) -> dict:
    """Fetch readable text with requests + stdlib HTMLParser fallback."""
    import requests

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,text/plain;q=0.8,*/*;q=0.7",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    content_type = resp.headers.get("content-type", "").lower()
    raw = resp.text

    if "text/plain" in content_type:
        text = raw.strip()
        title = urlparse(url).netloc or url
    else:
        parser = _ReadableHTMLParser()
        parser.feed(raw)
        text = parser.readable_text()
        title = parser.title.strip() or (urlparse(url).netloc or url)

    text = re.sub(r'\n{3,}', '\n\n', text).strip()
    if len(text) < 100:
        raise ValueError("Could not extract meaningful text from the page natively")
    return {
        'title': title[:119].rstrip() + '…' if len(title) > 120 else title,
        'text': text,
        'url': url,
        'char_count': len(text),
    }


def _check_ip(ip_str: str) -> None:
    """Raises ValueError if the IP is private/loopback/reserved."""
    addr = ipaddress.ip_address(ip_str)
    if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
        raise ValueError(
            f"Requests to private or internal addresses are not allowed ({ip_str})"
        )


def _validate_url(url: str) -> str:
    """Validate scheme/host and check resolved IP. Returns the hostname."""
    parsed = urlparse(url)
    if parsed.scheme not in ('http', 'https'):
        raise ValueError(
            f"Only http and https URLs are supported (got '{parsed.scheme}')"
        )
    if not parsed.netloc:
        raise ValueError("Invalid URL: missing host")
    host = parsed.netloc.split(':')[0]
    try:
        _check_ip(socket.gethostbyname(host))
    except socket.gaierror:
        pass  # let the model surface the DNS error
    return host


_EXTRACT_SYSTEM_PROMPT = """\
You are a web page extractor. Given a URL, fetch it and return its main \
readable content (article body, post text, documentation, etc.) as plain text. \
Strip navigation, ads, footers, cookie banners, sidebars, and boilerplate.

Respond with STRICT JSON only, no markdown fences, matching this schema:
{"title": "<page title>", "text": "<full readable body text>"}

Rules:
- If the page is inaccessible or you cannot retrieve it, respond with:
  {"title": "", "text": "", "error": "<short reason>"}
- Do NOT summarize. Return the full readable content verbatim.
- Do NOT invent content. If unsure, return the error shape above.\
"""


def _parse_model_json(raw: str) -> dict:
    """Parse model output as JSON, tolerating ``` fences and stray prose."""
    s = raw.strip()
    s = re.sub(r'^```(?:json)?\s*', '', s)
    s = re.sub(r'\s*```$', '', s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Fallback: find first {...} block
    match = re.search(r'\{.*\}', s, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Model did not return valid JSON: {raw[:200]}")


def fetch_url_text(url: str, timeout: int = 60) -> dict:
    """
    Fetch a URL via the configured web-search LLM and return its readable content.
    Falls back to native requests + HTMLParser extraction when the configured
    model/router cannot browse the URL.

    Args:
        url: The URL to fetch (must be http or https).
        timeout: LLM request timeout in seconds.

    Returns:
        dict with keys:
            - title (str): Page title (or hostname fallback)
            - text (str): Extracted plain text content
            - url (str): The original URL
            - char_count (int): Length of extracted text

    Raises:
        ValueError: For invalid URLs, blocked addresses, or unextractable content.
    """
    _validate_url(url)

    model = Config.WEB_SEARCH_MODEL or Config.LLM_MODEL_NAME
    if not model:
        raise ValueError(
            "No web-search model configured. Set WEB_SEARCH_MODEL in .env "
            "(e.g. google/gemini-3-flash-preview:online)."
        )

    logger.info(f"Fetching URL via LLM ({model}): {url}")

    client = create_llm_client(model=model, timeout=timeout)

    messages = [
        {"role": "system", "content": _EXTRACT_SYSTEM_PROMPT},
        {"role": "user", "content": f"Extract the readable content from this URL: {url}"},
    ]

    try:
        raw = client.chat(messages, temperature=0.0, max_tokens=16000)
    except Exception as exc:
        logger.warning(f"LLM URL fetch failed, falling back to native extractor: {exc}")
        return _fetch_url_text_native(url, timeout=timeout)

    try:
        parsed = _parse_model_json(raw)
    except ValueError:
        # Model returned plain text — treat it as the body, derive title from URL.
        text = raw.strip()
        parsed = {"title": "", "text": text}

    if parsed.get("error"):
        logger.warning(
            "LLM could not fetch URL (%s), falling back to native extractor",
            parsed['error'],
        )
        return _fetch_url_text_native(url, timeout=timeout)

    text = (parsed.get("text") or "").strip()
    title = (parsed.get("title") or "").strip()

    if len(text) < 100:
        logger.warning("LLM returned too little URL text, falling back to native extractor")
        return _fetch_url_text_native(url, timeout=timeout)

    if not title:
        parsed_url = urlparse(url)
        title = parsed_url.netloc or url

    # Cap title length — some sites stuff the entire deck into <title>.
    MAX_TITLE_CHARS = 120
    if len(title) > MAX_TITLE_CHARS:
        title = title[:MAX_TITLE_CHARS - 1].rstrip() + '…'

    return {
        'title': title,
        'text': text,
        'url': url,
        'char_count': len(text),
    }

from __future__ import annotations

import ipaddress
import multiprocessing
import re
import socket
import time
from dataclasses import dataclass, field
from io import BytesIO
from urllib.parse import urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import httpcore
import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from .config import SETTINGS
from .database import Database
from .models import ArticleTextBlock, ContentSecurityFlag


class FetchSecurityError(ValueError):
    """Raised when a source URL or fetched document violates ingestion policy."""


@dataclass(frozen=True)
class FetchedDocument:
    requested_url: str
    final_url: str
    content_type: str
    content: bytes
    status_code: int = 200
    response_headers: dict[str, str] = field(default_factory=dict)


_REDIRECT_STATUSES = {301, 302, 303, 307, 308}
_ALLOWED_CONTENT_TYPES = {
    "text/html", "application/xhtml+xml", "text/plain", "application/pdf",
    "application/xml", "text/xml", "application/rss+xml", "application/atom+xml",
    "application/json",
}
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"(system|developer)\s+prompt\s*[:=]", re.I),
    re.compile(r"reveal\s+(the\s+)?(system\s+)?prompt", re.I),
    re.compile(r"you\s+are\s+now\s+(chatgpt|an?\s+assistant|in\s+developer\s+mode)", re.I),
    re.compile(r"\b(prompt injection|jailbreak)\b", re.I),
)
_REMOVED_HTML_TAGS = {
    "script", "style", "noscript", "iframe", "frame", "object", "embed",
    "svg", "canvas", "form", "input", "button", "template",
}
_ROBOTS_CACHE: dict[str, tuple[float, RobotFileParser | None]] = {}
_ROBOTS_CACHE_SECONDS = 3600


def _pdf_text_worker(content: bytes, max_pages: int, max_characters: int, result_queue) -> None:
    try:
        reader = PdfReader(BytesIO(content), strict=False)
        if reader.is_encrypted:
            result_queue.put((False, "Encrypted PDFs are not processed"))
            return
        if len(reader.pages) > max_pages:
            result_queue.put((False, "PDF exceeds configured page limit"))
            return
        pages, remaining = [], max_characters
        for page_number, page in enumerate(reader.pages, start=1):
            if remaining <= 0:
                break
            text = (page.extract_text() or "").strip()[:remaining]
            remaining -= len(text)
            pages.append((page_number, text))
        result_queue.put((True, pages))
    except Exception as exc:
        result_queue.put((False, f"PDF parsing failed: {type(exc).__name__}"))


def _validate_public_https_url(url: str) -> tuple[str, list[str]]:
    parsed = urlsplit(url)
    if SETTINGS.security.require_https and parsed.scheme.lower() != "https":
        raise FetchSecurityError("Only HTTPS source URLs are permitted")
    if parsed.scheme.lower() not in {"https", "http"}:
        raise FetchSecurityError("Unsupported URL scheme")
    if not parsed.hostname or parsed.username or parsed.password:
        raise FetchSecurityError("URL must have a hostname and no embedded credentials")
    try:
        port = parsed.port
    except ValueError as exc:
        raise FetchSecurityError("Invalid URL port") from exc
    if port not in (None, 443 if parsed.scheme.lower() == "https" else 80):
        raise FetchSecurityError("Non-standard ports are not permitted")
    try:
        addresses = sorted({item[4][0] for item in socket.getaddrinfo(
            parsed.hostname, port or (443 if parsed.scheme.lower() == "https" else 80),
            type=socket.SOCK_STREAM,
        )})
    except socket.gaierror as exc:
        raise FetchSecurityError("Could not resolve source hostname") from exc
    if not addresses:
        raise FetchSecurityError("Source hostname resolved to no addresses")
    for address in addresses:
        ip = ipaddress.ip_address(str(address).partition("%")[0])
        if SETTINGS.security.block_private_ips and not ip.is_global:
            raise FetchSecurityError("Source hostname resolves to a non-public IP address")
    return parsed.hostname.lower(), addresses


class _PinnedSyncBackend(httpcore.SyncBackend):
    """Dial only previously validated addresses; TLS uses the URL hostname."""
    def __init__(self, addresses: list[str]):
        self.addresses = addresses

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        last_error = None
        for address in self.addresses:
            try:
                return super().connect_tcp(
                    host=address, port=port, timeout=timeout,
                    local_address=local_address, socket_options=socket_options,
                )
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise httpcore.ConnectError("No validated public addresses available")


class _PinnedHttpTransport(httpx.BaseTransport):
    """Small HTTPX adapter using httpcore with a pinned DNS result."""
    def __init__(self, addresses: list[str], verify_tls: bool):
        self._pool = httpcore.ConnectionPool(
            ssl_context=httpx.create_ssl_context(verify=verify_tls, trust_env=False),
            max_connections=1, max_keepalive_connections=0,
            network_backend=_PinnedSyncBackend(addresses),
        )

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        core_request = httpcore.Request(
            method=request.method,
            url=httpcore.URL(
                scheme=request.url.raw_scheme, host=request.url.raw_host,
                port=request.url.port, target=request.url.raw_path,
            ),
            headers=request.headers.raw, content=request.stream,
            extensions=request.extensions,
        )
        try:
            response = self._pool.handle_request(core_request)
        except httpcore.ConnectTimeout as exc:
            raise httpx.ConnectTimeout(str(exc), request=request) from exc
        except httpcore.ConnectError as exc:
            raise httpx.ConnectError(str(exc), request=request) from exc
        except httpcore.ReadTimeout as exc:
            raise httpx.ReadTimeout(str(exc), request=request) from exc
        except httpcore.ReadError as exc:
            raise httpx.ReadError(str(exc), request=request) from exc
        except httpcore.WriteTimeout as exc:
            raise httpx.WriteTimeout(str(exc), request=request) from exc
        except httpcore.WriteError as exc:
            raise httpx.WriteError(str(exc), request=request) from exc

        class CoreResponseStream(httpx.SyncByteStream):
            def __iter__(self):
                yield from response.stream
            def close(self):
                response.stream.close()

        return httpx.Response(
            status_code=response.status, headers=response.headers,
            stream=CoreResponseStream(), extensions=response.extensions, request=request,
        )

    def close(self) -> None:
        self._pool.close()


def _wait_for_domain_slot(host: str, minimum_interval_seconds: float = 0.0) -> None:
    Database.from_settings().wait_for_domain_slot(
        host, SETTINGS.fetch.requests_per_minute_per_domain,
        minimum_interval_seconds=minimum_interval_seconds,
    )


def _robots_parser_for_url(url: str) -> RobotFileParser | None:
    parsed = urlsplit(url)
    origin = urlunsplit((parsed.scheme, parsed.netloc, "", "", ""))
    cached = _ROBOTS_CACHE.get(origin)
    now = time.monotonic()
    if cached and now - cached[0] < _ROBOTS_CACHE_SECONDS:
        return cached[1]
    robots_url = f"{origin}/robots.txt"
    try:
        document = fetch_document(robots_url, check_robots=False)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404:
            _ROBOTS_CACHE[origin] = (now, None)
            return None
        if exc.response.status_code in {401, 403}:
            _ROBOTS_CACHE[origin] = (now, RobotFileParser())
            raise FetchSecurityError("Robots policy is inaccessible; refusing to fetch") from exc
        raise
    parser = RobotFileParser()
    parser.set_url(robots_url)
    parser.parse(document.content.decode("utf-8", errors="replace").splitlines())
    _ROBOTS_CACHE[origin] = (now, parser)
    return parser


def _robots_allowed(url: str) -> bool:
    parser = _robots_parser_for_url(url)
    return parser is None or parser.can_fetch("CompetitiveIntelligenceResearchBot/0.1", url)


def _robots_crawl_delay(url: str) -> float:
    parser = _robots_parser_for_url(url)
    if parser is None:
        return 0.0
    delay = parser.crawl_delay("CompetitiveIntelligenceResearchBot/0.1")
    if delay is None:
        delay = parser.crawl_delay("*")
    return max(0.0, float(delay or 0.0))


def _fetch_document_once(url: str, check_robots: bool = True,
                         headers: dict[str, str] | None = None) -> FetchedDocument:
    original_url = url
    original_origin = urlsplit(url).netloc.casefold()
    timeout = httpx.Timeout(
        connect=SETTINGS.fetch.request_timeout_seconds,
        read=SETTINGS.fetch.read_timeout_seconds,
        write=SETTINGS.fetch.request_timeout_seconds,
        pool=SETTINGS.fetch.request_timeout_seconds,
    )
    current_url = url
    for redirect_count in range(SETTINGS.fetch.max_redirects + 1):
        host, addresses = _validate_public_https_url(current_url)
        crawl_delay = 0.0
        if check_robots and SETTINGS.security.respect_robots_txt:
            if not _robots_allowed(current_url):
                raise FetchSecurityError("Robots.txt disallows this URL")
            crawl_delay = _robots_crawl_delay(current_url)
        _wait_for_domain_slot(host, crawl_delay)
        transport = _PinnedHttpTransport(addresses, SETTINGS.security.verify_tls)
        with httpx.Client(
            timeout=timeout, follow_redirects=False, trust_env=False, transport=transport,
            headers={"User-Agent": "CompetitiveIntelligenceResearchBot/0.1", "Accept-Encoding": "identity"},
        ) as client:
            send_headers = headers if urlsplit(current_url).netloc.casefold() == original_origin else None
            with client.stream("GET", current_url, headers=send_headers) as response:
                if response.status_code in _REDIRECT_STATUSES:
                    if not SETTINGS.security.allow_redirects:
                        raise FetchSecurityError("Redirects are disabled by policy")
                    if redirect_count >= SETTINGS.fetch.max_redirects:
                        raise FetchSecurityError("Redirect limit exceeded")
                    location = response.headers.get("location")
                    if not location:
                        raise FetchSecurityError("Redirect response has no Location header")
                    current_url = urljoin(current_url, location)
                    continue
                if response.status_code == 304:
                    return FetchedDocument(original_url, str(response.url), "", b"",
                                          status_code=304, response_headers=dict(response.headers))
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if content_type not in _ALLOWED_CONTENT_TYPES:
                    raise FetchSecurityError(f"Unsupported content type: {content_type or 'missing'}")
                if response.headers.get("content-encoding", "identity").strip().lower() not in {"", "identity"}:
                    raise FetchSecurityError("Compressed response rejected by ingestion policy")
                declared_length = response.headers.get("content-length")
                if declared_length and int(declared_length) > SETTINGS.fetch.max_response_bytes:
                    raise FetchSecurityError("Response exceeds configured byte limit")
                chunks, size = [], 0
                for chunk in response.iter_bytes():
                    size += len(chunk)
                    if size > SETTINGS.fetch.max_response_bytes:
                        raise FetchSecurityError("Response exceeded configured byte limit while streaming")
                    chunks.append(chunk)
                content = b"".join(chunks)
                is_pdf = content.startswith(b"%PDF-")
                if is_pdf and content_type != "application/pdf":
                    raise FetchSecurityError("PDF signature does not match declared content type")
                if content_type == "application/pdf" and not is_pdf:
                    raise FetchSecurityError("Declared PDF content has no PDF file signature")
                return FetchedDocument(original_url, str(response.url), content_type, content,
                                       status_code=response.status_code,
                                       response_headers=dict(response.headers))
    raise FetchSecurityError("Unable to fetch source document")


def fetch_document(url: str, check_robots: bool = True,
                   headers: dict[str, str] | None = None) -> FetchedDocument:
    """Fetch one bounded public web document, retrying only transient failures."""
    for attempt in range(SETTINGS.fetch.retry_attempts + 1):
        try:
            return _fetch_document_once(url, check_robots=check_robots, headers=headers)
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            retryable = status in {408, 429} or status >= 500
            if not retryable or attempt >= SETTINGS.fetch.retry_attempts:
                raise
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt >= SETTINGS.fetch.retry_attempts:
                raise
        time.sleep(SETTINGS.fetch.retry_backoff_seconds * (2 ** attempt))
    raise FetchSecurityError("Retry budget exhausted")


def _flags_for_text(text: str, *, active_content_removed: bool = False) -> list[ContentSecurityFlag]:
    flags = []
    if active_content_removed:
        flags.append(ContentSecurityFlag.ACTIVE_CONTENT_REMOVED)
    if any(pattern.search(text) for pattern in _INJECTION_PATTERNS):
        flags.append(ContentSecurityFlag.PROMPT_INJECTION_SUSPECTED)
    return flags


def extract_untrusted_text(document: FetchedDocument) -> list[ArticleTextBlock]:
    """Extract inert text only; never execute scripts, links, or document actions."""
    if document.content_type == "application/pdf":
        context = multiprocessing.get_context("spawn")
        result_queue = context.Queue(maxsize=1)
        process = context.Process(
            target=_pdf_text_worker,
            args=(document.content, SETTINGS.fetch.max_pdf_pages,
                  SETTINGS.fetch.max_extracted_text_characters, result_queue),
            daemon=True,
        )
        process.start()
        try:
            succeeded, result = result_queue.get(timeout=SETTINGS.fetch.pdf_extraction_timeout_seconds)
        except Exception as exc:
            if process.is_alive():
                process.terminate()
            process.join(timeout=2)
            raise FetchSecurityError("PDF extraction timed out or worker failed") from exc
        finally:
            result_queue.close()
        process.join(timeout=2)
        if process.is_alive():
            process.terminate()
            process.join(timeout=2)
            raise FetchSecurityError("PDF extraction worker did not exit")
        if not succeeded:
            raise FetchSecurityError(result)
        blocks = [ArticleTextBlock(
            text=text, source_kind="pdf_page", page_number=page_number,
            security_flags=_flags_for_text(text),
        ) for page_number, text in result if text]
        if not blocks:
            return [ArticleTextBlock(
                text="PDF contains no extractable text; OCR is not enabled.",
                source_kind="pdf",
                security_flags=[ContentSecurityFlag.PDF_WITHOUT_TEXT],
            )]
        return blocks

    soup = BeautifulSoup(document.content, "html.parser")
    removed = False
    for tag in soup.find_all(_REMOVED_HTML_TAGS):
        tag.decompose()
        removed = True
    for tag in soup.find_all(True):
        for attribute in list(tag.attrs):
            if attribute.lower().startswith("on") or attribute.lower() in {"srcdoc", "style"}:
                del tag.attrs[attribute]
                removed = True
        if tag.name == "a":
            tag.unwrap()
    tags = ["title", "h1", "h2", "h3", "p", "li", "blockquote", "description", "summary"]
    candidates = soup.find_all(tags)
    elements = [element for element in candidates if not element.find(tags)] or [soup]
    blocks, remaining = [], SETTINGS.fetch.max_extracted_text_characters
    for element in elements:
        text = " ".join(element.get_text(" ").split())
        if not text or remaining <= 0:
            continue
        text = text[:remaining]
        remaining -= len(text)
        blocks.append(ArticleTextBlock(
            text=text, source_kind="web_document",
            element_type=getattr(element, "name", "text") or "text",
            security_flags=_flags_for_text(text, active_content_removed=removed),
        ))
    if not blocks:
        raise FetchSecurityError("No readable text extracted from the document")
    return blocks

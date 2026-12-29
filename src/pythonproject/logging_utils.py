import json
import logging
from logging.handlers import RotatingFileHandler
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .config import SETTINGS, project_path


def safe_log_url(url: str) -> str:
    parts = urlsplit(url)
    hostname = parts.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    try:
        if parts.port:
            hostname = f"{hostname}:{parts.port}"
    except ValueError:
        pass
    return urlunsplit((parts.scheme, hostname, "/[path-redacted]" if parts.path not in {"", "/"} else parts.path,
                       "[redacted]" if parts.query else "", ""))


def safe_source_url(url: str) -> str:
    parts = urlsplit(url)
    sensitive_markers = ("token", "key", "password", "signature", "sig", "auth", "secret", "session", "code")
    safe_query = [
        (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not any(marker in key.casefold() for marker in sensitive_markers)
    ]
    hostname = parts.hostname or ""
    if ":" in hostname and not hostname.startswith("["):
        hostname = f"[{hostname}]"
    try:
        if parts.port:
            hostname = f"{hostname}:{parts.port}"
    except ValueError:
        pass
    return urlunsplit((parts.scheme, hostname, parts.path, urlencode(safe_query), ""))


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        event = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("event", "run_id", "company", "provider", "url", "article_id", "outcome", "details"):
            value = getattr(record, key, None)
            if value is not None:
                event[key] = value
        if record.exc_info:
            event["exception"] = self.formatException(record.exc_info)
        return json.dumps(event, ensure_ascii=False, default=str)


def configure_logging() -> logging.Logger:
    logger = logging.getLogger("pythonproject")
    logger.setLevel(getattr(logging, SETTINGS.logging.level.upper(), logging.INFO))
    if logger.handlers:
        return logger

    log_directory = project_path(SETTINGS.paths.log_directory)
    log_directory.mkdir(parents=True, exist_ok=True)
    formatter = JsonFormatter() if SETTINGS.logging.json_output else logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    handler = RotatingFileHandler(
        log_directory / "ingestion.log",
        maxBytes=SETTINGS.logging.rotation_megabytes * 1024 * 1024,
        backupCount=SETTINGS.logging.retention_files,
        encoding="utf-8",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    return logger






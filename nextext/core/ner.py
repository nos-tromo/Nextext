"""Named-entity-recognition agent: HTTP client for the out-of-process ``/gliner`` service.

Nextext no longer hosts GLiNER in-process. NER runs against an HTTP ``/gliner``
endpoint (e.g. ``nos-tromo/vllm-service`` behind the LiteLLM router) that accepts
text plus a label set and returns scored entities. This module owns the wire call
and the client-side tally onto the ``[Category, Entity, Frequency]`` table that
the pipeline, CLI exporter, and API schemas already consume.

The endpoint is resolved by :func:`nextext.utils.env_cfg.load_ner_env`:
``NER_API_BASE`` when set, else the central ``OPENAI_API_BASE`` (one trailing
``/v1`` stripped). When neither resolves NER is disabled and callers receive an
empty table. Failures are logged and swallowed: a transcript without entities is
preferable to a failed job.
"""

import re
from collections import Counter

import httpx as httpx  # explicit re-export so tests can monkeypatch ner.httpx
import pandas as pd
from loguru import logger

from nextext.core.inference_trace import correlation_headers, record_inference
from nextext.utils.env_cfg import load_ner_env
from nextext.utils.log_cfg import error_label

__all__ = ["NER_MODEL_ALIAS", "extract_entities"]

_NER_LABELS = [
    "date",
    "event",
    "fac",
    "group",
    "loc",
    "money",
    "org",
    "person",
    "time",
]
_NER_THRESHOLD = 0.3
# The /gliner service takes no model field; the audit log names it by its endpoint.
NER_MODEL_ALIAS = "gliner"
_NER_WORD_BUDGET = 512
_SENTENCE_RE = re.compile(
    r".+?(?:[.!?]+[\"')\]]*(?=\s+|$)|\n{2,}|$)",
    re.DOTALL,
)


def _chunk_text(text: str, word_budget: int = _NER_WORD_BUDGET) -> list[str]:
    """Split text into sentence-packed chunks within a word budget.

    A sentence longer than the budget (a transcript without punctuation is one)
    is split across chunks, so no word goes unsearched.

    Args:
        text (str): Raw input text.
        word_budget (int): Maximum whitespace-delimited words per chunk.

    Returns:
        list[str]: Ordered list of text chunks suitable for repeated NER inference.
    """
    sentences = [m.group(0).strip() for m in _SENTENCE_RE.finditer(text.strip()) if m.group(0).strip()] or [
        text.strip()
    ]
    chunks: list[str] = []
    current_words: list[str] = []
    for sentence in sentences:
        words = sentence.split()
        if current_words and len(current_words) + len(words) > word_budget:
            chunks.append(" ".join(current_words))
            current_words = []
        current_words.extend(words)
        while len(current_words) > word_budget:
            chunks.append(" ".join(current_words[:word_budget]))
            current_words = current_words[word_budget:]
    if current_words:
        chunks.append(" ".join(current_words))
    return chunks


def extract_entities(text: str, columns: list[str] | None = None) -> pd.DataFrame:
    """Tally named entities for ``text`` via the out-of-process ``/gliner`` service.

    The service URL is ``{base}/gliner`` for the resolved NER ``base``
    (``NER_API_BASE`` or the central ``OPENAI_API_BASE`` with one trailing ``/v1``
    stripped). When neither resolves NER is disabled: a warning is logged and an
    empty table is returned so callers proceed without entities. Each 512-word
    chunk is sent as a separate request;
    per-chunk transport/HTTP/JSON errors are logged and skipped so one bad chunk
    never loses the whole transcript's entities. Entities are kept when their
    score is at least :data:`_NER_THRESHOLD` and their text is at least 3
    characters long; labels are upper-cased and counts tallied.

    Args:
        text (str): The transcript text to analyse.
        columns (list[str] | None): Output column names. Defaults to
            ``["Category", "Entity", "Frequency"]``.

    Returns:
        pd.DataFrame: A ``[Category, Entity, Frequency]`` DataFrame. Empty (with
            those columns) when NER is disabled, the text is blank, or every
            request fails.
    """
    if columns is None:
        columns = ["Category", "Entity", "Frequency"]
    empty = pd.DataFrame(columns=pd.Index(columns)).reset_index(drop=True)

    config = load_ner_env()
    if not config.api_base:
        logger.warning(
            "NER requested but no endpoint is configured (NER_API_BASE and "
            "OPENAI_API_BASE both unset); returning no entities. Set NER_API_BASE "
            "or the central OPENAI_API_BASE to enable named-entity recognition."
        )
        return empty
    if not text or not text.strip():
        return empty

    headers: dict[str, str] = correlation_headers()
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    url = f"{config.api_base}/gliner"
    all_entities: list[tuple[str, str]] = []
    for chunk in _chunk_text(text):
        try:
            response = httpx.post(
                url,
                json={"text": chunk, "labels": _NER_LABELS},
                headers=headers,
                timeout=config.timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError, OSError) as exc:
            record_inference("ner", NER_MODEL_ALIAS, ok=False)
            logger.error("NER request to {} failed: {}", url, error_label(exc))
            continue

        if not isinstance(payload, dict):
            record_inference("ner", NER_MODEL_ALIAS, ok=False)
            logger.error("NER response from {} was not a JSON object; ignoring.", url)
            continue

        record_inference("ner", NER_MODEL_ALIAS, ok=True)
        for entity in payload.get("entities", []):
            text_val = str(entity.get("text", "")).strip()
            label = str(entity.get("label", "")).strip()
            try:
                score = float(entity.get("score", 0.0))
            except (ValueError, TypeError):
                score = 0.0
            if text_val and label and len(text_val) >= 3 and score >= _NER_THRESHOLD:
                all_entities.append((label.upper(), text_val))

    if not all_entities:
        return empty

    entity_counts = Counter(all_entities)
    return pd.DataFrame(
        [(label, entity, count) for (label, entity), count in entity_counts.items()],
        columns=pd.Index(columns),
    ).reset_index(drop=True)

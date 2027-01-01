"""Governed ALM copilot: deterministic template synthesis, optional screened LLM, audit log."""

import hashlib
import ipaddress
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from alm.config import AUDIT_LOG
from alm.rag.retriever import HybridRetriever, RetrievedChunk

URL_RE = re.compile(r"https?://\S+")
NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][-+]?\d+)?%?"
)


@dataclass(frozen=True)
class CopilotResponse:
    """Structured copilot answer with provenance, numeric screening result, and audit metadata."""

    answer: str
    model_mode: str
    retrieved: tuple[RetrievedChunk, ...]
    cited_chunk_ids: tuple[str, ...]
    numeric_payload_hash: str
    ungrounded_numbers: tuple[str, ...]
    fallback_reason: str | None
    audit_record: dict[str, Any]
    audit_logged_to_disk: bool


def canonical_json(payload: Mapping[str, Any]) -> str:
    """Deterministic canonical JSON string for hashing and prompt injection."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def payload_sha256(payload: Mapping[str, Any]) -> str:
    """SHA-256 hex digest of the canonical locked numeric payload."""
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def extract_number_tokens(
    text: str,
    ignore_chunk_ids: Sequence[str] = (),
) -> list[str]:
    """Extract numeric tokens from text while ignoring URLs and exact chunk IDs."""
    cleaned = URL_RE.sub(" ", text)
    for cid in ignore_chunk_ids:
        cleaned = cleaned.replace(cid, " ")
    return NUMBER_RE.findall(cleaned)


def _add_numeric_forms(val: float, allowed: set[float]) -> None:
    """Register exact and standard display-scaled numeric forms for a payload float."""
    if not math.isfinite(val):
        return
    allowed.add(val)
    allowed.add(abs(val))
    if abs(val) <= 10.0:
        pct = val * 100.0
        bp = val * 10_000.0
        allowed.update((pct, abs(pct), bp, abs(bp)))
    if abs(val) >= 1_000.0:
        millions = val / 1_000_000.0
        thousands = val / 1_000.0
        allowed.update((millions, abs(millions), thousands, abs(thousands)))


def _walk_payload_numbers(obj: Any, allowed: set[float]) -> None:
    """Recursively collect every allowed numeric value from a JSON-compatible payload."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        _add_numeric_forms(float(obj), allowed)
        return
    if isinstance(obj, str):
        for tok in extract_number_tokens(obj):
            val = float(tok.rstrip("%").replace(",", ""))
            if math.isfinite(val):
                allowed.add(val)
                allowed.add(abs(val))
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(key, str):
                for tok in extract_number_tokens(key):
                    val = float(tok.rstrip("%").replace(",", ""))
                    if math.isfinite(val):
                        allowed.add(val)
                        allowed.add(abs(val))
            _walk_payload_numbers(value, allowed)
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _walk_payload_numbers(item, allowed)


def collect_allowed_numbers(
    payload: Mapping[str, Any],
    retrieved: Sequence[RetrievedChunk],
) -> list[float]:
    """Return all numeric values grounded in the locked payload or retrieved chunks."""
    allowed: set[float] = set()
    _walk_payload_numbers(payload, allowed)
    for hit in retrieved:
        chunk = hit.chunk
        blob = f"{chunk.doc_title} {chunk.heading} {chunk.version_date} {chunk.text}"
        for tok in extract_number_tokens(blob):
            val = float(tok.rstrip("%").replace(",", ""))
            if math.isfinite(val):
                allowed.add(val)
                allowed.add(abs(val))
    return sorted(allowed)


def _token_is_grounded(token: str, allowed_values: Sequence[float]) -> bool:
    """Check whether a single numeric token matches an allowed number within rounding error."""
    raw = token.rstrip("%").replace(",", "")
    try:
        val = float(raw)
    except ValueError:
        return False
    if not math.isfinite(val):
        return False

    lower_raw = raw.lower()
    if "e" in lower_raw:
        return any(
            abs(val - a) <= max(1e-12, 1e-2 * max(abs(val), abs(a)))
            for a in allowed_values
        )
    if "." in raw:
        decimals = len(raw.split(".", 1)[1])
        tol = 0.5 * (10.0 ** (-decimals)) + 1e-9
        return any(abs(val - a) <= tol for a in allowed_values)

    # Integer literal: small integers (< 10) require exact match; larger values allow rounding.
    tol = 1e-6 if abs(val) < 10.0 else 0.5 + 1e-9
    return any(abs(val - a) <= tol for a in allowed_values)


def find_ungrounded_numbers(
    text: str,
    payload: Mapping[str, Any],
    retrieved: Sequence[RetrievedChunk],
) -> list[str]:
    """Numeric consistency screen: numbers in text that match no payload or chunk value.

    An empty result is not a guarantee: nothing here tests which quantity, scenario or unit a
    number was meant for, and a negative figure quoted without its sign passes.
    """
    chunk_ids = [hit.chunk.chunk_id for hit in retrieved]
    allowed = collect_allowed_numbers(payload, retrieved)
    tokens = extract_number_tokens(text, ignore_chunk_ids=chunk_ids)
    return [tok for tok in tokens if not _token_is_grounded(tok, allowed)]


def _first_sentences(text: str, max_chars: int = 280) -> str:
    """Return a concise excerpt from a chunk without altering any numbers."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    excerpt = parts[0] if parts else text.strip()
    if len(parts) > 1 and len(excerpt) + 1 + len(parts[1]) <= max_chars:
        excerpt = f"{excerpt} {parts[1]}"
    return excerpt


def _format_scalar(key: str, value: Any) -> str:
    """Format a locked payload scalar clearly without introducing ungrounded numbers."""
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, (int, float)):
        lower_k = key.lower()
        if "bp" in lower_k:
            return f"{value:+.2f} bp"
        if any(tag in lower_k for tag in ("pct", "rate", "yield", "irr", "weight", "rel_error")):
            if abs(value) < 1e-4 and value != 0.0:
                return f"{value:.2e}"
            return f"{value * 100.0:.2f}%"
        if any(tag in lower_k for tag in ("pv", "surplus", "cashflow", "payment", "lump")):
            return f"-${abs(value):,.2f}" if value < 0.0 else f"${value:,.2f}"
        return f"{value:.4f}"
    return str(value)


def render_template_answer(
    query: str,
    payload: Mapping[str, Any],
    retrieved: Sequence[RetrievedChunk],
) -> str:
    """Compose a deterministic grounded answer from the locked payload and retrieved chunks."""
    _ = query  # retained in audit log; omitted from body so user prose never injects numbers
    lines: list[str] = []
    val_date = payload.get("valuation_date")
    header = "### Governed ALM Copilot Response (Deterministic Template)"
    if val_date:
        header = f"{header} — Valuation Date: {val_date}"
    lines.append(header)
    lines.append("")
    lines.append("#### Locked Deterministic Engine Metrics")

    rendered_any = False

    curve_sec = payload.get("curve")
    if isinstance(curve_sec, Mapping):
        rendered_any = True
        par_items = [
            f"{k}: {_format_scalar('yield', v)}"
            for k, v in curve_sec.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool) and "spread" not in k.lower()
        ]
        if par_items:
            lines.append("- **Curve yields:** " + ", ".join(par_items))
        for k, v in curve_sec.items():
            if "spread" in k.lower() and isinstance(v, (int, float)):
                lines.append(f"- **{k}:** {_format_scalar(k, v)}")

    liab_sec = payload.get("liability")
    if isinstance(liab_sec, Mapping):
        rendered_any = True
        parts: list[str] = []
        for k, v in liab_sec.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                parts.append(f"{k}={_format_scalar(k, v)}")
        if parts:
            lines.append("- **Liability metrics:** " + ", ".join(parts))
        krd = liab_sec.get("krd")
        if isinstance(krd, Mapping):
            krd_str = ", ".join(f"{k}: {float(v):.4f}" for k, v in krd.items())
            lines.append(f"- **Liability KRD profile:** {krd_str}")

    port_sec = payload.get("portfolios")
    if isinstance(port_sec, Mapping):
        rendered_any = True
        for p_key, p_val in port_sec.items():
            if isinstance(p_val, Mapping):
                label = str(p_val.get("label", p_key))
                p_parts = [
                    f"{k}={_format_scalar(k, v)}"
                    for k, v in p_val.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                ]
                if p_parts:
                    lines.append(f"- **{label}:** " + ", ".join(p_parts))

    stress_sec = payload.get("stress_scenario")
    if isinstance(stress_sec, Mapping):
        rendered_any = True
        s_label = str(stress_sec.get("label", stress_sec.get("scenario_id", "Selected Scenario")))
        lines.append(f"- **Selected stress scenario:** {s_label}")
        if isinstance(stress_sec.get("liability_pv_change"), (int, float)):
            lines.append(
                "- **Liability PV change under shock:** "
                f"{_format_scalar('pv_change', stress_sec['liability_pv_change'])}"
            )
        s_ports = stress_sec.get("portfolios")
        if isinstance(s_ports, Mapping):
            for p_key, p_res in s_ports.items():
                if isinstance(p_res, Mapping) and isinstance(
                    p_res.get("surplus_change"), (int, float)
                ):
                    chg = _format_scalar("surplus_change", p_res["surplus_change"])
                    pct = p_res.get("surplus_change_pct_liab")
                    pct_str = (
                        f" ({_format_scalar('pct', pct)} of base liability PV)"
                        if isinstance(pct, (int, float))
                        else ""
                    )
                    # show the portfolio's name: the saved key is an identifier
                    known = port_sec.get(p_key) if isinstance(port_sec, Mapping) else None
                    name = known.get("label", p_key) if isinstance(known, Mapping) else p_key
                    lines.append(f"- **Surplus change, {name}:** {chg}{pct_str}")

    if not rendered_any:
        for k, v in payload.items():
            if k == "valuation_date":
                continue
            if isinstance(v, (int, float, str)) and not isinstance(v, bool):
                lines.append(f"- **{k}:** {_format_scalar(k, v)}")

    lines.append("")
    lines.append("#### Retrieved Actuarial Standards & Methodology References")
    for hit in retrieved:
        c = hit.chunk
        excerpt = _first_sentences(c.text)
        lines.append(
            f"- `[{c.chunk_id}]` **{c.doc_title} — {c.heading}** ({c.version_date}): {excerpt}"
        )

    lines.append("")
    lines.append(
        "*Governance note: Every numerical figure above comes strictly from the locked "
        "deterministic JSON payload or retrieved reference summaries.*"
    )
    return "\n".join(lines)


def api_base_problem(api_base: str) -> str | None:
    """Why an endpoint is refused, or None. The app is public, so only public https is allowed."""
    parts = urllib_parse.urlsplit(api_base.strip())
    host = (parts.hostname or "").lower()
    if parts.scheme != "https" or not host:
        return "the API base URL must start with https://"
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return "local and internal hosts are not allowed"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None if "." in host else "local and internal hosts are not allowed"
    return None if address.is_global else "private network addresses are not allowed"


class _NoRedirect(urllib_request.HTTPRedirectHandler):
    """Refuse redirects: a checked public endpoint must not forward the call elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001
        return None


def _open_without_redirects(req: urllib_request.Request, timeout: float) -> Any:
    return urllib_request.build_opener(_NoRedirect).open(req, timeout=timeout)


def _call_openai_compatible(
    query: str,
    payload: Mapping[str, Any],
    retrieved: Sequence[RetrievedChunk],
    api_key: str,
    api_base: str,
    model: str,
    temperature: float,
    http_opener: Callable[..., Any] | None = None,
) -> str:
    """Call an OpenAI-compatible chat completions endpoint via urllib without logging the key."""
    context_lines = [
        f"[{h.chunk.chunk_id}] {h.chunk.doc_title} — {h.chunk.heading}: {h.chunk.text}"
        for h in retrieved
    ]
    system_prompt = (
        "You are an actuarial ALM copilot. Answer concisely using ONLY numbers present in "
        "the locked JSON payload or retrieved reference excerpts. Do not perform new arithmetic "
        "or invent any figures. Cite chunk IDs in square brackets."
    )
    user_prompt = (
        f"Question: {query}\n\n"
        f"Locked Numeric Payload JSON:\n{canonical_json(payload)}\n\n"
        "Retrieved References:\n" + "\n".join(context_lines)
    )
    body = json.dumps(
        {
            "model": model,
            "temperature": float(temperature),
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    endpoint = f"{api_base.rstrip('/')}/chat/completions"
    req = urllib_request.Request(
        endpoint,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    opener = _open_without_redirects if http_opener is None else http_opener
    with opener(req, timeout=30) as resp:
        raw_bytes = resp.read()
    parsed = json.loads(raw_bytes.decode("utf-8"))
    content = parsed["choices"][0]["message"]["content"]
    if not isinstance(content, str) or not content.strip():
        raise ValueError("the reply has no text")
    return content.strip()


def write_audit_record(record: Mapping[str, Any], path: Path | None = AUDIT_LOG) -> bool:
    """Append one JSONL audit record; return False gracefully if filesystem is read-only."""
    if path is None:
        return False
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, sort_keys=True, ensure_ascii=True)
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
        return True
    except OSError:
        return False


def answer_query(
    query: str,
    payload: Mapping[str, Any],
    retriever: HybridRetriever,
    mode: str = "template",
    api_key: str | None = None,
    api_base: str = "https://api.openai.com/v1",
    model: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_k: int = 3,
    audit_log_path: Path | None = AUDIT_LOG,
    http_opener: Callable[..., Any] | None = None,
) -> CopilotResponse:
    """Answer a user query with locked numeric grounding, optional guarded LLM, and audit log."""
    if mode not in {"template", "llm"}:
        raise ValueError(f"mode must be 'template' or 'llm', got {mode!r}")

    retrieved = tuple(retriever.search(query, top_k=top_k))
    cited_ids = tuple(hit.chunk.chunk_id for hit in retrieved)
    p_hash = payload_sha256(payload)
    template_answer = render_template_answer(query=query, payload=payload, retrieved=retrieved)

    final_answer = template_answer
    effective_mode = "template"
    fallback_reason: str | None = None
    ungrounded: list[str] = []

    if mode == "llm":
        if not api_key or not api_key.strip():
            fallback_reason = "No API key provided; used deterministic template mode."
        elif problem := api_base_problem(api_base):
            fallback_reason = f"Endpoint refused: {problem}. Used deterministic template mode."
        else:
            try:
                candidate = _call_openai_compatible(
                    query=query,
                    payload=payload,
                    retrieved=retrieved,
                    api_key=api_key.strip(),
                    api_base=api_base,
                    model=model,
                    temperature=temperature,
                    http_opener=http_opener,
                )
                ungrounded = find_ungrounded_numbers(candidate, payload, retrieved)
                if ungrounded:
                    effective_mode = "llm_rejected_fallback_template"
                    fallback_reason = (
                        "Numeric consistency screening rejected the LLM reply: these numbers "
                        f"match nothing in the locked payload or retrieved chunks: {ungrounded}. "
                        "Fell back to deterministic template mode."
                    )
                    final_answer = template_answer
                else:
                    effective_mode = "llm"
                    final_answer = candidate
            except (
                urllib_error.URLError,
                HTTPException,
                TimeoutError,
                KeyError,
                IndexError,
                TypeError,
                ValueError,
                OSError,
            ) as exc:
                effective_mode = "llm_error_fallback_template"
                fallback_reason = (
                    f"LLM endpoint unavailable ({type(exc).__name__}); "
                    "fell back to deterministic template mode."
                )
                final_answer = template_answer

    audit_record: dict[str, Any] = {
        "timestamp": datetime.now(UTC).isoformat(),
        "query": query,
        "model_mode": effective_mode,
        "temperature": float(temperature) if mode == "llm" else 0.0,
        "retrieved_chunk_ids": list(cited_ids),
        "numeric_payload_hash": p_hash,
    }
    logged = write_audit_record(audit_record, path=audit_log_path)

    return CopilotResponse(
        answer=final_answer,
        model_mode=effective_mode,
        retrieved=retrieved,
        cited_chunk_ids=cited_ids,
        numeric_payload_hash=p_hash,
        ungrounded_numbers=tuple(ungrounded),
        fallback_reason=fallback_reason,
        audit_record=audit_record,
        audit_logged_to_disk=logged,
    )

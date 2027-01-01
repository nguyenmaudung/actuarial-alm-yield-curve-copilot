"""Tests for knowledge base provenance, retriever, numeric guard, endpoint guard and audit log."""

import io
import ipaddress
import json
import socket
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest

from alm.config import KB_DIR
from alm.rag import endpoint
from alm.rag.copilot import (
    _call_openai_compatible,
    answer_query,
    find_ungrounded_numbers,
    payload_sha256,
)
from alm.rag.endpoint import EndpointRefused, api_base_problem, is_public_address, open_public
from alm.rag.retriever import HybridRetriever, named_references

PUBLIC_IP = "93.184.216.34"


@pytest.fixture(autouse=True)
def fake_dns(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[str]]:
    """No test uses real DNS: a name answers with a public address unless the test says else."""
    answers: dict[str, list[str]] = {}

    def _resolve(host: str, _port: int) -> list[str]:
        if host in answers:
            return answers[host]
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return [PUBLIC_IP]
        return [host]

    monkeypatch.setattr(endpoint, "resolve_host", _resolve)
    return answers


@contextmanager
def _local_server(handler: type[BaseHTTPRequestHandler]) -> Iterator[int]:
    """Serve `handler` on a loopback port for the duration of the block."""
    server = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()


def _sample_payload() -> dict[str, Any]:
    """Representative locked numeric payload for copilot unit tests."""
    return {
        "valuation_date": "2026-12-31",
        "curve": {
            "2Y": 0.0498,
            "10Y": 0.0521,
            "30Y": 0.0559,
            "spread_2s10s_bp": 23.0,
        },
        "liability": {
            "curve_pv": 16850000.0,
            "effective_duration": 10.42,
            "effective_convexity": 141.5,
            "krd": {"2Y": 0.24, "5Y": 1.05, "10Y": 6.81, "30Y": 2.32},
        },
        "portfolios": {
            "classical": {
                "label": "Classical Redington (flat yield)",
                "pv_rel_error": 1.5e-10,
                "krd_mismatch_l2": 1.12,
            },
            "curve_matched": {
                "label": "KRD-optimized (curve-based)",
                "pv_rel_error": 2.0e-11,
                "krd_mismatch_l2": 0.14,
            },
        },
        "stress_scenario": {
            "scenario_id": "parallel_down_200bp",
            "label": "Parallel -200 bp",
            "liability_pv_change": 3920000.0,
            "portfolios": {
                "classical": {"surplus_change": 45000.0, "surplus_change_pct_liab": 0.0027},
                "curve_matched": {"surplus_change": 22000.0, "surplus_change_pct_liab": 0.0013},
                "unimmunized": {"surplus_change": -2150000.0, "surplus_change_pct_liab": -0.1276},
            },
        },
    }


def test_knowledge_base_front_matter_and_disclaimer() -> None:
    """Every knowledge base file contains required front matter and original-summary notice."""
    md_files = sorted(KB_DIR.glob("*.md"))
    assert len(md_files) == 5

    for path in md_files:
        text = path.read_text(encoding="utf-8")
        assert "title:" in text
        assert "official_url:" in text
        assert "version_date:" in text
        assert "Summary written for this project - read the original" in text


@pytest.mark.parametrize(
    ("query", "expected_doc_id"),
    [
        (
            "What does ASOP 23 require for data quality review, sufficiency, and imperfect data?",
            "asop_23_data_quality",
        ),
        (
            "When does ASOP 41 apply to actuarial communications, reports, and subsequent events?",
            "asop_41_actuarial_communications",
        ),
        (
            "How does ASOP 56 address model risk, hold-out data, overfitting, and validation?",
            "asop_56_modeling",
        ),
        (
            "What does the CAS AI Primer recommend on prompt injection, automation bias, and code?",
            "cas_ai_primer_2026",
        ),
        (
            "What are the conditions for Redington immunization and key-rate duration matching?",
            "redington_immunization",
        ),
    ],
)
def test_retriever_returns_right_document_for_canonical_questions(
    query: str,
    expected_doc_id: str,
) -> None:
    """Hybrid BM25 + TF-IDF RRF retriever ranks the expected document first."""
    retriever = HybridRetriever.from_directory(KB_DIR)
    hits = retriever.search(query, top_k=3)

    assert len(hits) == 3
    assert hits[0].chunk.doc_id == expected_doc_id
    # Determinism check
    hits_again = retriever.search(query, top_k=3)
    assert [h.chunk.chunk_id for h in hits] == [h.chunk.chunk_id for h in hits_again]


def test_template_mode_cites_valid_ids_and_introduces_no_ungrounded_numbers(
    tmp_path: Path,
) -> None:
    """Every cited chunk ID exists and template answers contain no ungrounded numbers."""
    retriever = HybridRetriever.from_directory(KB_DIR)
    payload = _sample_payload()
    log_path = tmp_path / "prompt_audit_log.jsonl"

    # Deliberately include ungrounded numbers (999, 77.5) in the user query.
    resp = answer_query(
        query="Why did Redington immunization help under a 999 bp or 77.5% rate shock?",
        payload=payload,
        retriever=retriever,
        mode="template",
        audit_log_path=log_path,
    )

    assert resp.model_mode == "template"
    assert len(resp.cited_chunk_ids) == 3
    for cid in resp.cited_chunk_ids:
        assert cid in retriever.chunk_ids

    ungrounded = find_ungrounded_numbers(resp.answer, payload, resp.retrieved)
    assert ungrounded == [], f"Template answer had ungrounded numbers: {ungrounded}"

    # Stress lines name the portfolio; the saved key "curve_matched" is not reader-facing.
    assert "Surplus change, KRD-optimized (curve-based):" in resp.answer
    assert "curve_matched" not in resp.answer

    assert resp.numeric_payload_hash == payload_sha256(payload)
    assert resp.audit_logged_to_disk is True
    logged_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(logged_lines) == 1
    record = json.loads(logged_lines[0])
    assert record["numeric_payload_hash"] == resp.numeric_payload_hash
    assert record["retrieved_chunk_ids"] == list(resp.cited_chunk_ids)


def test_llm_mode_rejects_hallucinated_numbers_and_falls_back(tmp_path: Path) -> None:
    """LLM replies introducing numbers absent from payload/chunks must be rejected."""
    retriever = HybridRetriever.from_directory(KB_DIR)
    payload = _sample_payload()
    secret_key = "sk-test-never-log-this-key"

    def _fake_hallucinating_opener(_req: Any, timeout: int = 30) -> io.BytesIO:
        _ = timeout
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "On 2026-12-31, liability PV was $16,850,000.00 and a "
                                "fabricated stress loss of 88.42% occurred."
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")
        return io.BytesIO(body)

    resp = answer_query(
        query="Summarize Redington stress results under ASOP 56.",
        payload=payload,
        retriever=retriever,
        mode="llm",
        api_key=secret_key,
        audit_log_path=tmp_path / "audit.jsonl",
        http_opener=_fake_hallucinating_opener,
    )

    assert resp.model_mode == "llm_rejected_fallback_template"
    assert "88.42%" in resp.ungrounded_numbers
    assert resp.fallback_reason is not None
    assert find_ungrounded_numbers(resp.answer, payload, resp.retrieved) == []
    # Secret API key must never leak into answer, fallback reason, or audit log.
    assert secret_key not in resp.answer
    assert secret_key not in resp.fallback_reason
    assert secret_key not in json.dumps(resp.audit_record)


def test_numeric_screen_is_not_a_guarantee() -> None:
    """The limit the documents state: real numbers in the wrong place, or unsigned, pass."""
    payload = {"surplus_change": -512.0, "effective_duration": 9.5}
    reply = "Effective duration is 512 years and the surplus rose $9.50."
    assert find_ungrounded_numbers(reply, payload, []) == []


def test_llm_mode_accepts_strictly_grounded_reply(tmp_path: Path) -> None:
    """LLM replies using only numbers from the locked payload and retrieved chunks pass."""
    retriever = HybridRetriever.from_directory(KB_DIR)
    payload = _sample_payload()

    def _fake_grounded_opener(_req: Any, timeout: int = 30) -> io.BytesIO:
        _ = timeout
        body = json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "As of 2026-12-31, the 10Y par yield is 5.21% and liability "
                                "effective duration is 10.42 years, matching ASOP 56 governance."
                            )
                        }
                    }
                ]
            }
        ).encode("utf-8")
        return io.BytesIO(body)

    resp = answer_query(
        query="What is the 10Y par yield and liability effective duration under ASOP 56?",
        payload=payload,
        retriever=retriever,
        mode="llm",
        api_key="sk-test-valid",
        audit_log_path=tmp_path / "audit.jsonl",
        http_opener=_fake_grounded_opener,
    )

    assert resp.model_mode == "llm"
    assert resp.ungrounded_numbers == ()
    assert resp.fallback_reason is None
    assert "5.21%" in resp.answer


def test_documents_named_in_the_query_are_always_retrieved() -> None:
    """Naming a standard must return it, even when other words match a different document."""
    retriever = HybridRetriever.from_directory(KB_DIR)

    def _docs(query: str) -> list[str]:
        return [hit.chunk.doc_id for hit in retriever.search(query, top_k=3)]

    assert "asop_56_modeling" in _docs(
        "What is the 10Y par yield and liability effective duration under ASOP 56?"
    )
    both = _docs("Compare ASOP No. 23 and ASOP 41 for the Redington duration results.")
    assert {"asop_23_data_quality", "asop_41_actuarial_communications"} <= set(both)
    assert "redington_immunization" in both
    assert len(both) == 3
    # A bare number is not a reference to a standard, and neither is part of a decimal.
    assert named_references("What changes under a 41 bp shock?") == []
    assert named_references("ASOP view of a 5.6% yield") == []
    assert named_references("Apply ASOP No. 56.") == ["asop_56_modeling"]


@pytest.mark.parametrize(
    "api_base",
    [
        "http://api.openai.com/v1",
        "https://localhost:11434/v1",
        "https://localhost./v1",
        "https://127.0.0.1/v1",
        "https://127.1/v1",
        "https://0177.0.0.1/v1",
        "https://0x7f.0.0.1/v1",
        "https://2130706433/v1",
        "https://169.254.43518/v1",
        "https://10.0.0.5/v1",
        "https://192.168.1.1/v1",
        "https://100.100.100.200/latest",
        "https://169.254.169.254/latest",
        "https://168.63.129.16/metadata",
        "https://224.0.0.1/v1",
        "https://[::1]/v1",
        "https://[::ffff:127.0.0.1]/v1",
        "https://[::127.0.0.1]/v1",
        "https://[64:ff9b::a9fe:a9fe]/v1",
        "https://[fd00:ec2::254]/v1",
        "https://[fe80::1]/v1",
        "https://[fec0::1]/v1",
        "https://metadata.internal/v1",
        "https://metadata.google.internal./v1",
        "https://intranet/v1",
        "https://user:password@api.openai.com/v1",
        "https://127.0.0.1\\@api.openai.com/v1",
        "https://%31%32%37%2e0.0.1/v1",
        "https://api.openai.com/v1?next=x",
        "https://api.openai.com/v1#x",
        "https://api.openai.com /v1",
        "https://[::1/v1",
        "https://api.openai.com:99999/v1",
    ],
)
def test_llm_mode_refuses_unsafe_endpoints_without_calling_them(
    tmp_path: Path,
    api_base: str,
) -> None:
    """A public app must not be usable to send requests into private networks."""

    def _must_not_be_called(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("the endpoint was contacted")

    resp = answer_query(
        query="Explain ASOP 23.",
        payload=_sample_payload(),
        retriever=HybridRetriever.from_directory(KB_DIR),
        mode="llm",
        api_key="sk-test",
        api_base=api_base,
        audit_log_path=tmp_path / "audit.jsonl",
        http_opener=_must_not_be_called,
    )

    assert resp.model_mode == "template"
    assert resp.fallback_reason is not None
    assert resp.fallback_reason.startswith("Endpoint refused")


@pytest.mark.parametrize(
    "body",
    [{"choices": []}, {"choices": [{"message": {"content": None}}]}, {"error": "no"}, []],
)
def test_llm_mode_falls_back_on_a_malformed_reply(tmp_path: Path, body: Any) -> None:
    """Empty or null replies must not be shown as answers or crash the app."""

    def _opener(_req: Any, timeout: int = 30) -> io.BytesIO:
        _ = timeout
        return io.BytesIO(json.dumps(body).encode("utf-8"))

    resp = answer_query(
        query="Explain ASOP 23.",
        payload=_sample_payload(),
        retriever=HybridRetriever.from_directory(KB_DIR),
        mode="llm",
        api_key="sk-test",
        audit_log_path=tmp_path / "audit.jsonl",
        http_opener=_opener,
    )

    assert resp.model_mode == "llm_error_fallback_template"
    assert resp.answer.startswith("### Governed ALM Copilot Response")


def test_readonly_audit_log_falls_back_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the audit log path is read-only, answer_query returns the record without failing."""
    retriever = HybridRetriever.from_directory(KB_DIR)
    payload = _sample_payload()
    real_open = Path.open

    def _deny_audit_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "audit.jsonl":
            raise PermissionError("read-only filesystem")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _deny_audit_open)

    resp = answer_query(
        query="Explain ASOP 23 data quality checks.",
        payload=payload,
        retriever=retriever,
        mode="template",
        audit_log_path=tmp_path / "readonly" / "audit.jsonl",
    )

    assert resp.audit_logged_to_disk is False
    assert resp.audit_record["numeric_payload_hash"] == resp.numeric_payload_hash
    assert resp.audit_record["model_mode"] == "template"


@pytest.mark.parametrize(
    "addresses",
    [
        ["127.0.0.1"],
        ["10.1.2.3"],
        ["169.254.169.254"],
        ["::1"],
        ["fd00:ec2::254"],
        [PUBLIC_IP, "192.168.0.1"],
        [],
    ],
)
def test_a_name_that_resolves_to_a_private_address_is_refused(
    addresses: list[str],
    fake_dns: dict[str, list[str]],
) -> None:
    """The host name looks public; what it resolves to decides."""
    fake_dns["llm.example.com"] = addresses
    problem = api_base_problem("https://llm.example.com/v1")
    assert problem == "private network addresses are not allowed"


def test_a_name_that_cannot_be_resolved_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_such_host(_host: str, _port: int) -> list[str]:
        raise socket.gaierror("no such host")

    monkeypatch.setattr(endpoint, "resolve_host", _no_such_host)
    problem = api_base_problem("https://nowhere.example.com/v1")
    assert problem == "the host name could not be resolved"


@pytest.mark.parametrize(
    "api_base",
    [
        "https://api.openai.com/v1",
        "https://api.openai.com./v1",
        "https://my-llm.example.co.uk:8443/openai/v1",
        "https://8.8.8.8/v1",
        "https://[2606:4700:4700::1111]/v1",
        "  https://api.openai.com/v1  ",
    ],
)
def test_public_https_endpoints_are_accepted(api_base: str) -> None:
    assert api_base_problem(api_base) is None


def test_address_classification_of_wrapped_and_public_addresses() -> None:
    assert is_public_address("::ffff:8.8.8.8") and is_public_address("64:ff9b::808:808")
    assert not is_public_address("::ffff:10.0.0.1")
    assert not is_public_address("2002:7f00:1::")  # 6to4 around 127.0.0.1


def test_llm_mode_is_off_in_the_browser_build(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "emscripten")
    assert "in-browser demo" in str(api_base_problem("https://api.openai.com/v1"))


@pytest.mark.parametrize("scheme", ["http", "https"])
def test_the_address_is_checked_again_when_connecting(
    scheme: str,
    fake_dns: dict[str, list[str]],
) -> None:
    """DNS rebinding: public at the first look, private at the moment of connecting."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(0.5)
        url = f"{scheme}://rebind.example.com:{listener.getsockname()[1]}/v1"
        assert api_base_problem(url.replace("http://", "https://")) is None
        fake_dns["rebind.example.com"] = ["127.0.0.1"]

        with pytest.raises(URLError) as failure:
            open_public(Request(url, data=b"{}"), timeout=5)

        assert isinstance(failure.value.reason, EndpointRefused)
        with pytest.raises(TimeoutError):
            listener.accept()  # nothing ever connected


def test_the_checked_address_is_used_under_the_typed_host_name(
    fake_dns: dict[str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Connecting by address must not change the Host header or the TLS server name."""
    hosts: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            hosts.append(self.headers["Host"])
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"ok")

        def log_message(self, *args: Any) -> None:
            pass

    fake_dns["llm.example.com"] = ["127.0.0.1"]
    monkeypatch.setattr(endpoint, "is_public_address", lambda _address: True)  # loopback stand-in
    with _local_server(_Handler) as port:
        request = Request(f"http://llm.example.com:{port}/v1", data=b"{}")
        with open_public(request, timeout=5) as response:
            assert response.read() == b"ok"
    assert hosts == [f"llm.example.com:{port}"]

    handshake: list[bytes] = []
    with socket.create_server(("127.0.0.1", 0)) as listener:

        def _read_client_hello() -> None:
            connection, _ = listener.accept()
            with connection:
                handshake.append(connection.recv(65536))

        reader = threading.Thread(target=_read_client_hello, daemon=True)
        reader.start()
        secure = Request(f"https://llm.example.com:{listener.getsockname()[1]}/v1", data=b"{}")
        with pytest.raises(URLError):
            open_public(secure, timeout=5)
        reader.join(timeout=5)
    assert b"llm.example.com" in handshake[0]  # server name indication is sent in the clear


def test_llm_call_does_not_follow_redirects(monkeypatch: pytest.MonkeyPatch) -> None:
    """A public endpoint must not be able to bounce the server's request to another address."""
    monkeypatch.setattr(endpoint, "is_public_address", lambda _address: True)  # loopback stand-in
    hits: list[str] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            self.send_response(302)
            self.send_header("Location", "/internal")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"choices": [{"message": {"content": "leaked"}}]}')

        def log_message(self, *args: Any) -> None:
            pass

    with _local_server(_Handler) as port, pytest.raises(HTTPError) as failure:
        _call_openai_compatible(
            query="q",
            payload=_sample_payload(),
            retrieved=[],
            api_key="sk-test",
            api_base=f"http://127.0.0.1:{port}",
            model="m",
            temperature=0.0,
        )

    assert failure.value.code == 302
    assert hits == []


def test_template_answer_keeps_the_percent_sign_on_very_small_changes(tmp_path: Path) -> None:
    payload = _sample_payload()
    payload["stress_scenario"]["portfolios"]["curve_matched"] = {
        "surplus_change": 637.19,
        "surplus_change_pct_liab": 0.000039,
    }

    resp = answer_query(
        query="Explain ASOP 23.",
        payload=payload,
        retriever=HybridRetriever.from_directory(KB_DIR),
        audit_log_path=tmp_path / "audit.jsonl",
    )

    assert "(0.0039% of base liability PV)" in resp.answer
    assert find_ungrounded_numbers(resp.answer, payload, resp.retrieved) == []


def test_screen_accepts_small_amounts_published_to_three_decimals_of_a_million() -> None:
    payload = {"surplus_change": 637.19}
    assert find_ungrounded_numbers("The surplus rose +$0.001M.", payload, []) == []
    assert find_ungrounded_numbers("The surplus rose +$0.002M.", payload, []) == ["0.002"]

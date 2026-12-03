"""Comprehensive test suite for Project 01 HTTP Verification Client and Adapter.

Tests cover:
1. Successful HTTP request.
2. Response schema validation.
3. Evidence ID preservation.
4. Metadata preservation.
5. Request ID preservation.
6. 400 error handling (INVALID_REQUEST).
7. 422 error handling (Unprocessable Content).
8. 503 service unavailable (MODEL_UNAVAILABLE).
9. Connection timeout.
10. Bounded retry behavior for transient errors.
11. No retry for deterministic validation failures (400 / 422).
12. Inference failure handling (500 without retries).
13. Mock client behavior (supported, contradicted, error modes).
14. Configuration loading from environment.
15. Empty evidence handling in mapping utilities.
16. Backward compatibility with existing retrieval-only routes.
17. Real-service smoke test against live Project 02 (when online).
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app
from app.schemas.shared_contract import (
    SharedClaimIn,
    SharedEvidenceRequest,
    Verdict,
)


def _make_dummy_response_payload(
    request_id: str = "req-001",
    verdict: Verdict = Verdict.SUPPORTED,
    chunk_ids: list[str] | None = None,
) -> dict[str, Any]:
    cids = chunk_ids or ["chunk_01"]
    return {
        "contract_version": "1.0.0",
        "request_id": request_id,
        "analysis_id": "test-analysis-uuid",
        "status": "completed",
        "verifier": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli@6f5cf0a2b59cabb106aca4c287eed12e357e90eb",
        "threshold_version": "v2_empirical_calibrated",
        "thresholds_used": {
            "entailment_threshold": 0.80,
            "contradiction_threshold": 0.70,
            "conflict_threshold": 0.40,
        },
        "score_semantics": "heuristic_decision_score_uncalibrated: Not a probability.",
        "summary": {
            "total_claims": 1,
            "supported": 1 if verdict == Verdict.SUPPORTED else 0,
            "contradicted": 1 if verdict == Verdict.CONTRADICTED else 0,
            "insufficient": 1 if verdict == Verdict.INSUFFICIENT else 0,
            "supported_rate": 1.0 if verdict == Verdict.SUPPORTED else 0.0,
            "contradicted_rate": 1.0 if verdict == Verdict.CONTRADICTED else 0.0,
            "insufficient_rate": 1.0 if verdict == Verdict.INSUFFICIENT else 0.0,
            "conflict_count": 0,
            "entity_mismatch_count": 0,
        },
        "claims": [
            {
                "claim_id": "c1",
                "text": "Full-time employees receive 20 days PTO.",
                "answer_start": 0,
                "answer_end": 40,
                "verdict": verdict.value,
                "explanation": f"Claim verified as {verdict.value}.",
                "heuristic_score": 0.95,
                "conflict_detected": False,
                "conflict_categories": [],
                "entity_resolution": {"overall_status": "exact_match", "can_verify_nli": True},
                "supporting_chunk_ids": cids if verdict == Verdict.SUPPORTED else [],
                "contradicting_chunk_ids": cids if verdict == Verdict.CONTRADICTED else [],
                "forward_passes": len(cids),
                "evidence_scores": [
                    {
                        "chunk_id": cid,
                        "document_id": "doc_hr",
                        "retrieval_score": 0.92,
                        "retrieval_rank": idx + 1,
                        "retrieval_strategy": "bm25",
                        "entailment": 0.95 if verdict == Verdict.SUPPORTED else 0.05,
                        "contradiction": 0.95 if verdict == Verdict.CONTRADICTED else 0.05,
                        "neutral": 0.90 if verdict == Verdict.INSUFFICIENT else 0.05,
                    }
                    for idx, cid in enumerate(cids)
                ],
            }
        ],
    }


def _make_dummy_request(
    request_id: str = "req-001",
    chunk_ids: list[str] | None = None,
) -> SharedEvidenceRequest:
    build_shared_evidence_request = pytest.importorskip("app.services.verification_client").build_shared_evidence_request
    cids = chunk_ids or ["chunk_01"]
    hits = [
        {
            "id": cid,
            "document_id": "doc_hr",
            "title": "HR Handbook",
            "text": "Full-time employees receive 20 days PTO each year.",
            "score": 0.92,
            "fusion_meta": {"bm25_rank": idx + 1},
        }
        for idx, cid in enumerate(cids)
    ]
    return build_shared_evidence_request(
        request_id=request_id,
        query="What is the PTO policy?",
        answer="Full-time employees receive 20 days PTO.",
        retrieved_hits=hits,
        claims=[
            SharedClaimIn(
                claim_id="c1",
                text="Full-time employees receive 20 days PTO.",
                answer_start=0,
                answer_end=40,
            )
        ],
    )


# ============================================================================
# Unit Tests
# ============================================================================


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_01_successful_http_request() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    req = _make_dummy_request("req-test-01")
    resp_body = _make_dummy_response_payload("req-test-01", Verdict.SUPPORTED)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/v1/verifications"
        return httpx.Response(200, json=resp_body)

    transport = httpx.MockTransport(handler)
    async with VerificationClient(transport=transport) as client:
        result = await client.verify(req)

    assert result.contract_version == "1.0.0"
    assert result.request_id == "req-test-01"
    assert result.status == "completed"
    assert len(result.claims) == 1
    assert result.claims[0].verdict == Verdict.SUPPORTED
    assert result.summary.supported == 1


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_02_response_schema_validation() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationResponseSchemaError = _vc.VerificationResponseSchemaError
    req = _make_dummy_request("req-test-02")

    # 1. Invalid JSON body
    def handler_invalid_json(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"invalid non-json response text")

    async with VerificationClient(transport=httpx.MockTransport(handler_invalid_json)) as client:
        with pytest.raises(VerificationResponseSchemaError) as exc_info:
            await client.verify(req)
        assert "Failed to parse verification response as JSON" in str(exc_info.value)

    # 2. Schema violation: missing required contract fields
    def handler_invalid_schema(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "completed", "incomplete": True})

    async with VerificationClient(transport=httpx.MockTransport(handler_invalid_schema)) as client:
        with pytest.raises(VerificationResponseSchemaError) as exc_info:
            await client.verify(req)
        assert "does not conform to SharedVerificationResponse" in str(exc_info.value)


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_03_evidence_id_preservation() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    target_chunks = ["doc_eng_c0001", "doc_fin_c0042"]
    req = _make_dummy_request("req-test-03", chunk_ids=target_chunks)
    resp_body = _make_dummy_response_payload("req-test-03", chunk_ids=target_chunks)

    captured_chunk_ids: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        data = json.loads(request.content)
        for c in data.get("evidence_chunks", []):
            captured_chunk_ids.append(c["chunk_id"])
        return httpx.Response(200, json=resp_body)

    async with VerificationClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.verify(req)

    # Assert exact chunk IDs reached Project 02 payload
    assert captured_chunk_ids == target_chunks
    # Assert exact chunk IDs reflected in response scores
    resp_chunk_ids = [s["chunk_id"] for s in result.claims[0].evidence_scores]
    assert resp_chunk_ids == target_chunks


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_04_metadata_preservation() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    build_shared_evidence_request = _vc.build_shared_evidence_request
    map_retrieval_hit_to_evidence_chunk = _vc.map_retrieval_hit_to_evidence_chunk
    hit = {
        "id": "chunk_meta_01",
        "document_id": "doc_meta",
        "title": "Security Standards",
        "text": "MFA is mandated across production environments.",
        "score": 0.895,
        "effective_date": "2025-06-01",
        "source_metadata": {
            "section": "3.1.2",
            "tier": "enterprise",
            "nested": {"audit_ref": "SOC2-CC6"},
        },
    }
    chunk_in = map_retrieval_hit_to_evidence_chunk(hit, rank=1, strategy="hybrid")
    assert chunk_in.chunk_id == "chunk_meta_01"
    assert chunk_in.effective_date == "2025-06-01"
    assert chunk_in.source_metadata["section"] == "3.1.2"
    assert chunk_in.source_metadata["nested"]["audit_ref"] == "SOC2-CC6"

    req = build_shared_evidence_request(
        request_id="req-test-04",
        query="Is MFA required?",
        answer="MFA is mandated.",
        retrieved_hits=[hit],
        retrieval_strategy="hybrid",
    )

    captured_payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        captured_payload = json.loads(request.content)
        return httpx.Response(200, json=_make_dummy_response_payload("req-test-04"))

    async with VerificationClient(transport=httpx.MockTransport(handler)) as client:
        await client.verify(req)

    sent_chunk = captured_payload["evidence_chunks"][0]
    assert sent_chunk["effective_date"] == "2025-06-01"
    assert sent_chunk["source_metadata"]["section"] == "3.1.2"
    assert sent_chunk["source_metadata"]["nested"]["audit_ref"] == "SOC2-CC6"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_05_request_id_preservation() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    trace_id = "trace-uuid-998877-xyz"
    req = _make_dummy_request(trace_id)
    resp_body = _make_dummy_response_payload(trace_id)

    received_req_id = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal received_req_id
        data = json.loads(request.content)
        received_req_id = data.get("request_id", "")
        return httpx.Response(200, json=resp_body)

    async with VerificationClient(transport=httpx.MockTransport(handler)) as client:
        result = await client.verify(req)

    assert received_req_id == trace_id
    assert result.request_id == trace_id


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_06_400_error_handling() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationValidationError = _vc.VerificationValidationError
    req = _make_dummy_request("req-test-06")
    err_body = {
        "contract_version": "1.0.0",
        "request_id": "req-test-06",
        "status": "failed",
        "error": {
            "error_code": "INVALID_REQUEST",
            "message": "Unsupported strategy 'lexical'",
            "details": {},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json=err_body)

    async with VerificationClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(VerificationValidationError) as exc_info:
            await client.verify(req)

    err = exc_info.value
    assert err.status_code == 400
    assert err.request_id == "req-test-06"
    assert err.error_detail is not None
    assert err.error_detail.error_code == "INVALID_REQUEST"
    assert "Unsupported strategy" in err.message


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_07_422_error_handling() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationValidationError = _vc.VerificationValidationError
    req = _make_dummy_request("req-test-07")
    pydantic_422_body = {
        "detail": [
            {
                "loc": ["body", "evidence_chunks"],
                "msg": "List should have at least 1 item after validation, not 0",
                "type": "too_short",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(422, json=pydantic_422_body)

    async with VerificationClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(VerificationValidationError) as exc_info:
            await client.verify(req)

    assert exc_info.value.status_code == 422
    assert "too_short" in exc_info.value.message


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_08_503_service_unavailable() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationServiceUnavailableError = _vc.VerificationServiceUnavailableError
    req = _make_dummy_request("req-test-08")
    err_body = {
        "contract_version": "1.0.0",
        "request_id": "req-test-08",
        "status": "failed",
        "error": {
            "error_code": "MODEL_UNAVAILABLE",
            "message": "Requested DeBERTa checkpoint is not available on host",
            "details": {},
        },
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json=err_body)

    # Use max_retries=1 to verify retry exhaustion
    async with VerificationClient(
        transport=httpx.MockTransport(handler), max_retries=1
    ) as client:
        with pytest.raises(VerificationServiceUnavailableError) as exc_info:
            await client.verify(req)

    assert exc_info.value.status_code == 503
    assert exc_info.value.error_detail is not None
    assert exc_info.value.error_detail.error_code == "MODEL_UNAVAILABLE"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_09_connection_timeout() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationTimeoutError = _vc.VerificationTimeoutError
    req = _make_dummy_request("req-test-09")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Socket read timed out")

    async with VerificationClient(
        transport=httpx.MockTransport(handler), max_retries=1
    ) as client:
        with pytest.raises(VerificationTimeoutError) as exc_info:
            await client.verify(req)

    assert "timed out after 2 attempt(s)" in str(exc_info.value)
    assert exc_info.value.request_id == "req-test-09"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_10_bounded_retry_behavior() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    req = _make_dummy_request("req-test-10")
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            # First 2 attempts return 503
            return httpx.Response(
                503,
                json={
                    "status": "failed",
                    "error": {"error_code": "MODEL_UNAVAILABLE", "message": "warming up"},
                },
            )
        # 3rd attempt succeeds
        return httpx.Response(200, json=_make_dummy_response_payload("req-test-10"))

    # max_retries=2 allows 3 total attempts
    async with VerificationClient(
        transport=httpx.MockTransport(handler), max_retries=2
    ) as client:
        result = await client.verify(req)

    assert call_count == 3
    assert result.status == "completed"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_11_no_retry_for_deterministic_validation_failures() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationValidationError = _vc.VerificationValidationError
    req = _make_dummy_request("req-test-11")
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            422,
            json={"detail": "Schema validation failure"},
        )

    async with VerificationClient(
        transport=httpx.MockTransport(handler), max_retries=3
    ) as client:
        with pytest.raises(VerificationValidationError):
            await client.verify(req)

    # Must fail immediately on attempt 1 without retries
    assert call_count == 1


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_12_inference_failure_handling() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationInferenceError = _vc.VerificationInferenceError
    req = _make_dummy_request("req-test-12")
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            500,
            json={
                "contract_version": "1.0.0",
                "request_id": "req-test-12",
                "status": "failed",
                "error": {
                    "error_code": "INFERENCE_FAILURE",
                    "message": "CUDA out-of-memory during tensor contraction",
                },
            },
        )

    async with VerificationClient(
        transport=httpx.MockTransport(handler), max_retries=3
    ) as client:
        with pytest.raises(VerificationInferenceError) as exc_info:
            await client.verify(req)

    # Inference failures are deterministic; zero retries allowed
    assert call_count == 1
    assert exc_info.value.status_code == 500
    assert exc_info.value.error_detail is not None
    assert exc_info.value.error_detail.error_code == "INFERENCE_FAILURE"


@pytest.mark.p02_integration
@pytest.mark.anyio
async def test_13_mock_client_behavior() -> None:
    _vc = pytest.importorskip("app.services.verification_client")
    MockVerificationClient = _vc.MockVerificationClient
    VerificationInferenceError = _vc.VerificationInferenceError
    VerificationServiceUnavailableError = _vc.VerificationServiceUnavailableError
    VerificationTimeoutError = _vc.VerificationTimeoutError
    req = _make_dummy_request("req-mock-01")

    # 1. Standard supported outcome
    async with MockVerificationClient(default_verdict=Verdict.SUPPORTED) as mock:
        resp = await mock.verify(req)
        assert resp.status == "completed"
        assert resp.claims[0].verdict == Verdict.SUPPORTED
        assert mock.call_count == 1

    # 2. Contradicted outcome with per-claim override
    async with MockVerificationClient(
        claim_verdicts={"c1": Verdict.CONTRADICTED}
    ) as mock:
        resp = await mock.verify(req)
        assert resp.claims[0].verdict == Verdict.CONTRADICTED
        assert resp.summary.contradicted == 1

    # 3. Simulate unavailable
    async with MockVerificationClient(simulate_unavailable=True) as mock:
        with pytest.raises(VerificationServiceUnavailableError):
            await mock.verify(req)

    # 4. Simulate timeout
    async with MockVerificationClient(simulate_timeout=True) as mock:
        with pytest.raises(VerificationTimeoutError):
            await mock.verify(req)

    # 5. Simulate inference failure
    async with MockVerificationClient(simulate_inference_error=True) as mock:
        with pytest.raises(VerificationInferenceError):
            await mock.verify(req)


def test_14_configuration_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    # Default settings
    default_cfg = Settings()
    assert default_cfg.verification_service_url == "http://localhost:8001"
    assert default_cfg.verification_timeout_seconds == 30.0
    assert default_cfg.verification_max_retries == 2
    assert default_cfg.verification_enabled is False

    # Overridden via environment
    monkeypatch.setenv("VERIFICATION_SERVICE_URL", "http://custom-verifier:8080")
    monkeypatch.setenv("VERIFICATION_TIMEOUT_SECONDS", "15.5")
    monkeypatch.setenv("VERIFICATION_MAX_RETRIES", "4")
    monkeypatch.setenv("VERIFICATION_ENABLED", "true")

    overridden_cfg = Settings()
    assert overridden_cfg.verification_service_url == "http://custom-verifier:8080"
    assert overridden_cfg.verification_timeout_seconds == 15.5
    assert overridden_cfg.verification_max_retries == 4
    assert overridden_cfg.verification_enabled is True


@pytest.mark.p02_integration
def test_15_empty_evidence_handling() -> None:
    # 1. Empty retrieval hits raises VerificationValidationError
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationValidationError = _vc.VerificationValidationError
    build_shared_evidence_request = _vc.build_shared_evidence_request
    map_retrieval_hit_to_evidence_chunk = _vc.map_retrieval_hit_to_evidence_chunk
    with pytest.raises(VerificationValidationError) as exc_info:
        build_shared_evidence_request(
            request_id="req-empty",
            query="Valid query",
            answer="Valid answer",
            retrieved_hits=[],
        )
    assert "must not be empty" in str(exc_info.value)

    # 2. Blank chunk_id raises VerificationValidationError
    with pytest.raises(VerificationValidationError) as exc_info:
        map_retrieval_hit_to_evidence_chunk(
            {"id": "   ", "document_id": "doc1", "text": "Some text"}, rank=1
        )
    assert "missing valid chunk_id" in str(exc_info.value)

    # 3. Non-numeric score raises VerificationValidationError
    with pytest.raises(VerificationValidationError) as exc_info:
        map_retrieval_hit_to_evidence_chunk(
            {"id": "c1", "document_id": "d1", "text": "t", "score": "invalid_score"}, rank=1
        )
    assert "non-numeric score" in str(exc_info.value)


def test_16_backward_compatibility_with_existing_evaluation_routes() -> None:
    """Ensure existing health and retrieval-only evaluation routes function without regression."""
    from app.core.config import settings
    client = TestClient(app, headers={"X-EvalForge-Service-Token": settings.service_token})

    # 1. Health check probe
    h_resp = client.get("/health")
    assert h_resp.status_code == 200
    assert h_resp.json()["status"] == "ok"

    # 2. Existing documents listing route
    d_resp = client.get("/api/v1/documents")
    assert d_resp.status_code == 200
    assert isinstance(d_resp.json(), list)


@pytest.mark.p02_integration
@pytest.mark.downstream_integration
@pytest.mark.anyio
async def test_17_real_service_smoke_test() -> None:
    """Real-service smoke test against live Project 02 verification service.

    Only executes when Project 02 is running on http://localhost:8001.
    Skipped cleanly otherwise.
    """
    _vc = pytest.importorskip("app.services.verification_client")
    VerificationClient = _vc.VerificationClient
    VerificationClientError = _vc.VerificationClientError
    service_url = "http://localhost:8001"

    # Probe live service availability with a strict 1s timeout
    try:
        async with httpx.AsyncClient(timeout=1.0) as probe_client:
            probe = await probe_client.get(f"{service_url}/health")
            if probe.status_code != 200 or probe.json().get("status") != "ok":
                pytest.skip("Project 02 service responded but is not in healthy state.")
    except Exception:
        pytest.skip("Project 02 verification service is not running on localhost:8001.")

    req = _make_dummy_request("smoke-live-001")
    async with VerificationClient(service_url=service_url, timeout_seconds=10.0) as client:
        try:
            result = await client.verify(req)
            assert result.contract_version == "1.0.0"
            assert result.status == "completed"
            assert len(result.claims) >= 1
        except VerificationClientError as exc:
            # If model weights unavailable or uninitialized on host, verify clean error wrapping
            assert exc.status_code in (200, 503)

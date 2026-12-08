import httpx

from app import feature_workflow, workflow
from app.llm_errors import chained_failure_detail, failure_detail, retryable


def status_error(status):
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.test/chat"))
    return httpx.HTTPStatusError("model rejected request", request=response.request, response=response)


def test_failure_details_do_not_include_response_or_credentials():
    assert failure_detail(status_error(401)) == "http_401"
    assert failure_detail(httpx.TimeoutException("secret prompt")) == "timeout"
    assert failure_detail(ValueError("secret response")) == "invalid_model_response"
    assert not retryable(status_error(401))
    assert retryable(status_error(429))
    assert retryable(status_error(503))
    assert retryable(httpx.TimeoutException("timeout"))


def test_non_retryable_model_error_keeps_sanitized_cause(monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, "_config", lambda name, default="": "test-key" if name == "DEEPSEEK_API_KEY" else default)

    def rejected(state):
        calls.append(1)
        raise status_error(401)

    monkeypatch.setattr(workflow, "_request_report", rejected)
    try:
        workflow.generate({"evidence": []})
    except RuntimeError as exc:
        assert str(exc) == "llm_failed"
        assert chained_failure_detail(exc) == "http_401"
    else:
        raise AssertionError("expected model failure")
    assert len(calls) == 1


def test_retryable_model_error_retries_once(monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, "_config", lambda name, default="": "test-key" if name == "DEEPSEEK_API_KEY" else default)

    def unavailable(state):
        calls.append(1)
        raise status_error(503)

    monkeypatch.setattr(workflow, "_request_report", unavailable)
    try:
        workflow.generate({"evidence": []})
    except RuntimeError as exc:
        assert chained_failure_detail(exc) == "http_503"
    else:
        raise AssertionError("expected model failure")
    assert len(calls) == 2


def test_failed_analysis_persists_only_safe_detail(monkeypatch):
    monkeypatch.setattr(workflow, "sample_view", lambda spec: {
        "source_name": "VIT taper bearing", "source_url": "https://zenodo.org/records/22109737",
        "source_md5": "official-md5", "source_file_id": "anonymous",
        "values_sha256": "hash", "sample_rate_hz": 12800,
        "channel": "x", "window_index": 0, "rpm": 1100,
    })

    def fail(state):
        raise RuntimeError("llm_failed") from status_error(401)

    monkeypatch.setattr(workflow.graph, "invoke", fail)
    saved = []
    monkeypatch.setattr(workflow, "save_analysis", saved.append)
    result = workflow.run_analysis("case-e", "inspect")
    assert result == saved[0]
    assert result["error_code"] == "llm_failed"
    assert result["error_detail"] == "http_401"
    assert "secret" not in str(result)


def test_feature_model_path_does_not_retry_authentication_error(monkeypatch):
    calls = []
    monkeypatch.setattr(feature_workflow, "_config", lambda name, default="": "test-key" if name == "DEEPSEEK_API_KEY" else default)

    class Client:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def post(self, *args, **kwargs):
            calls.append(1)
            return httpx.Response(401, request=httpx.Request("POST", "https://example.test/chat"))

    monkeypatch.setattr(feature_workflow.httpx, "Client", Client)
    try:
        feature_workflow.generate({"metrics": {}, "evidence": []})
    except RuntimeError as exc:
        assert chained_failure_detail(exc) == "http_401"
    else:
        raise AssertionError("expected model failure")
    assert len(calls) == 1

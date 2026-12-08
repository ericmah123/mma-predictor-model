import pytest
import requests

from mma_predictor.models import justify


def _http_error(status):
    resp = requests.Response()
    resp.status_code = status
    resp._content = b"{}"
    return requests.HTTPError(response=resp)


def _run(monkeypatch, errors):
    """Run generate_justification with _call_gemini raising `errors` in order,
    then succeeding. Returns the number of calls made."""
    calls = []

    def fake(api_key, prompt):
        calls.append(1)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return "SUMMARY: ok"

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(justify, "_call_gemini", fake)
    monkeypatch.setattr(justify, "build_prompt", lambda r: "p")
    monkeypatch.setattr(justify.time, "sleep", lambda s: None)
    try:
        justify.generate_justification({})
    finally:
        return len(calls)


def test_retries_503_then_succeeds(monkeypatch):
    assert _run(monkeypatch, [_http_error(503), _http_error(503)]) == 3


def test_gives_up_after_max_attempts(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(justify, "_call_gemini", lambda k, p: (_ for _ in ()).throw(_http_error(503)))
    monkeypatch.setattr(justify, "build_prompt", lambda r: "p")
    monkeypatch.setattr(justify.time, "sleep", lambda s: None)
    with pytest.raises(justify.JustificationFailed):
        justify.generate_justification({})


@pytest.mark.parametrize("status", [400, 402, 403])
def test_does_not_retry_client_errors(monkeypatch, status):
    assert _run(monkeypatch, [_http_error(status)]) == 1

import json

import httpx
import pytest

from app.openrouter import OpenRouterEmbedder, OpenRouterError, OpenRouterReranker


def make(handler, **kwargs):
    client = httpx.Client(transport=httpx.MockTransport(handler))
    kwargs.setdefault("sleep", lambda seconds: None)
    return OpenRouterEmbedder("test-key", client=client, **kwargs)


def reply(request):
    inputs = json.loads(request.content)["input"]
    data = [{"index": i, "embedding": [float(len(text))]} for i, text in enumerate(inputs)]
    return httpx.Response(200, json={"data": data[::-1]})  # deliberately out of order


def test_batches_and_restores_order():
    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return reply(request)

    embedder = make(handler, batch_size=2)
    assert embedder.embed(["a", "bb", "ccc"]) == [[1.0], [2.0], [3.0]]
    assert [len(body["input"]) for body in sent] == [2, 1]
    assert all(body["provider"] == {"data_collection": "deny"} for body in sent)
    assert embedder.calls == 2


def test_retries_rate_limit_then_succeeds():
    statuses = iter([429, 503])
    waits = []

    def handler(request):
        status = next(statuses, None)
        return httpx.Response(status) if status else reply(request)

    assert make(handler, sleep=waits.append).embed(["a"]) == [[1.0]]
    assert waits == [1, 2]


def test_gives_up_after_the_last_attempt():
    with pytest.raises(OpenRouterError, match="gave up after 3"):
        make(lambda request: httpx.Response(500), attempts=3).embed(["a"])


def test_does_not_retry_a_bad_key():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(401, text="bad key")

    with pytest.raises(OpenRouterError, match="401"):
        make(handler).embed(["a"])
    assert len(seen) == 1


def test_missing_key_fails_before_any_request():
    with pytest.raises(OpenRouterError, match="not set"):
        OpenRouterEmbedder("").embed(["a"])


def test_short_response_is_rejected():
    with pytest.raises(OpenRouterError):
        make(lambda request: httpx.Response(200, json={"data": []})).embed(["a"])


def reranker(results):
    def handler(request):
        assert json.loads(request.content) == {
            "model": "cohere/rerank-5-fast",
            "query": "q",
            "documents": ["a", "b"],
            "top_n": 2,
            "provider": {"data_collection": "deny"},
        }
        return httpx.Response(200, json={"results": results})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return OpenRouterReranker("test-key", client=client)


def test_rerank_returns_indexes_in_order():
    results = [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]
    assert reranker(results).rerank("q", ["a", "b"], 2) == [(1, 0.9), (0, 0.2)]


@pytest.mark.parametrize("results", [[], [{"index": 5}], [{"index": 0}, {"index": 0}], [{}], [{"index": 0}]])
def test_rerank_rejects_a_bad_response(results):
    with pytest.raises(OpenRouterError):
        reranker(results).rerank("q", ["a", "b"], 2)

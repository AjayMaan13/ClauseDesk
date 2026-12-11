"""The only place that talks to OpenRouter."""

import time

import httpx

BASE_URL = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
RETRY_STATUS = {429, 500, 502, 503, 504, 529}


class OpenRouterError(Exception):
    pass


class OpenRouterEmbedder:
    model = EMBEDDING_MODEL

    def __init__(
        self,
        api_key: str,
        client: httpx.Client | None = None,
        batch_size: int = 64,
        attempts: int = 4,
        sleep=time.sleep,
    ):
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=60)
        self._batch_size = batch_size
        self._attempts = attempts
        self._sleep = sleep
        self.calls = 0  # successful requests

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self._batch_size]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        data = self._post(
            "/embeddings",
            {
                "model": self.model,
                "input": batch,
                "provider": {"data_collection": "deny"},
            },
        ).get("data")
        if not data or len(data) != len(batch):
            raise OpenRouterError("embeddings response does not match the request")
        self.calls += 1
        return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]

    def _post(self, path: str, body: dict) -> dict:
        if not self._api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is not set (see .env)")
        for attempt in range(1, self._attempts + 1):
            try:
                response = self._client.post(
                    BASE_URL + path,
                    json=body,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
            except httpx.TransportError as error:
                failure = f"network error: {error}"
            else:
                if response.status_code == 200:
                    return response.json()
                failure = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in RETRY_STATUS:
                    raise OpenRouterError(failure)
            if attempt < self._attempts:
                self._sleep(2 ** (attempt - 1))
        raise OpenRouterError(f"gave up after {self._attempts} attempts, last: {failure}")

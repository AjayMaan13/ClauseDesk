"""The only place that talks to OpenRouter."""

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

BASE_URL = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
RERANK_MODEL = "cohere/rerank-5-fast"
CHAT_MODEL = "anthropic/claude-haiku-5.5"
RETRY_STATUS = {429, 500, 502, 503, 504, 529}


class OpenRouterError(Exception):
    pass


class OpenRouterClient:
    """Shared request handling: auth, privacy setting and retries."""

    def __init__(
        self,
        api_key: str,
        client: httpx.Client | None = None,
        attempts: int = 4,
        sleep=time.sleep,
    ):
        self._api_key = api_key
        self._client = client or httpx.Client(timeout=60)
        self._attempts = attempts
        self._sleep = sleep
        self.calls = 0  # successful requests

    def _post(self, path: str, body: dict) -> dict:
        if not self._api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is not set (see .env)")
        body = {**body, "provider": {"data_collection": "deny"}}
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
                    self.calls += 1
                    return response.json()
                failure = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in RETRY_STATUS:
                    raise OpenRouterError(failure)
            if attempt < self._attempts:
                self._sleep(2 ** (attempt - 1))
        raise OpenRouterError(f"gave up after {self._attempts} attempts, last: {failure}")


    def _stream(self, path: str, body: dict) -> Iterator[dict]:
        """Yield server-sent chunks. Retries only until the first chunk arrives."""
        if not self._api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is not set (see .env)")
        body = {**body, "stream": True, "provider": {"data_collection": "deny"}}
        started = False
        for attempt in range(1, self._attempts + 1):
            try:
                with self._client.stream(
                    "POST",
                    BASE_URL + path,
                    json=body,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                ) as response:
                    if response.status_code == 200:
                        self.calls += 1
                        for line in response.iter_lines():
                            if not line.startswith("data:"):  # ": ..." lines keep it alive
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                return
                            chunk = json.loads(data)
                            if "error" in chunk:  # failures after HTTP 200 arrive here
                                raise OpenRouterError(f"stream error: {str(chunk['error'])[:300]}")
                            started = True
                            yield chunk
                        raise OpenRouterError("the stream ended early")
                    response.read()
                    failure = f"HTTP {response.status_code}: {response.text[:300]}"
                    if response.status_code not in RETRY_STATUS:
                        raise OpenRouterError(failure)
            except json.JSONDecodeError as error:
                raise OpenRouterError("the stream sent invalid JSON") from error
            except httpx.TransportError as error:
                if started:
                    raise OpenRouterError(f"the stream broke: {error}") from error
                failure = f"network error: {error}"
            if attempt < self._attempts:
                self._sleep(2 ** (attempt - 1))
        raise OpenRouterError(f"gave up after {self._attempts} attempts, last: {failure}")


class OpenRouterEmbedder(OpenRouterClient):
    model = EMBEDDING_MODEL

    def __init__(self, api_key: str, batch_size: int = 64, **kwargs):
        super().__init__(api_key, **kwargs)
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self._batch_size]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        data = self._post("/embeddings", {"model": self.model, "input": batch}).get("data")
        if not data or len(data) != len(batch):
            raise OpenRouterError("embeddings response does not match the request")
        return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]


class OpenRouterReranker(OpenRouterClient):
    model = RERANK_MODEL

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """(index into `documents`, relevance score), most relevant first."""
        results = self._post(
            "/rerank",
            {"model": self.model, "query": query, "documents": documents, "top_n": top_n},
        ).get("results")
        order = [item.get("index") for item in results or []]
        if not order or len(set(order)) != len(order) or any(
            not isinstance(index, int) or not 0 <= index < len(documents) for index in order
        ):
            raise OpenRouterError("rerank response does not match the request")
        scores = [item.get("relevance_score") for item in results]
        if not all(isinstance(score, (int, float)) for score in scores):
            raise OpenRouterError("rerank response has no scores")
        return list(zip(order, scores))


@dataclass(frozen=True)
class ChatReply:
    message: dict  # as returned, so reasoning_details survive the next turn
    usage: dict

    @property
    def tool_calls(self) -> list[dict]:
        return self.message.get("tool_calls") or []

    @property
    def text(self) -> str:
        return (self.message.get("content") or "").strip()


class OpenRouterChat(OpenRouterClient):
    model = CHAT_MODEL

    def chat(self, messages: list[dict], tools: list[dict], tool_choice: str = "auto") -> ChatReply:
        data = self._post(
            "/chat/completions",
            {
                "model": self.model,
                "messages": messages,
                "tools": tools,
                "tool_choice": tool_choice,
                "max_tokens": 1000,
            },
        )
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            raise OpenRouterError(f"unexpected chat response: {str(data)[:300]}") from None
        return ChatReply(message, data.get("usage") or {})

    def stream(
        self,
        messages: list[dict],
        tools: list[dict],
        tool_choice: str,
        on_text: Callable[[str], None],
    ) -> ChatReply:
        """Like chat(), but hands each piece of text to on_text as it arrives."""
        text: list[str] = []
        calls: dict[int, dict] = {}
        reasoning: list[dict] = []
        usage: dict = {}
        finished = False
        body = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": 1000,
        }
        for chunk in self._stream("/chat/completions", body):
            usage = chunk.get("usage") or usage
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            if piece := delta.get("content"):
                text.append(piece)
                on_text(piece)
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(
                    part.get("index", 0),
                    {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                )
                function = part.get("function") or {}
                call["id"] = part.get("id") or call["id"]
                call["function"]["name"] = function.get("name") or call["function"]["name"]
                call["function"]["arguments"] += function.get("arguments") or ""
            for detail in delta.get("reasoning_details") or []:
                _merge_reasoning(reasoning, detail)
            finished = finished or bool(choice.get("finish_reason"))
        if not finished:
            raise OpenRouterError("the stream ended without finishing")

        message: dict = {"role": "assistant", "content": "".join(text) or None}
        if calls:
            message["tool_calls"] = [calls[index] for index in sorted(calls)]
        if reasoning:
            message["reasoning_details"] = reasoning
        return ChatReply(message, usage)


def _merge_reasoning(blocks: list[dict], piece: dict) -> None:
    """Streamed reasoning arrives in fragments that must be rejoined."""
    last = blocks[-1] if blocks else None
    if last and (last.get("index"), last.get("type")) == (piece.get("index"), piece.get("type")):
        for key, value in piece.items():
            if key in ("text", "summary", "data") and value:
                last[key] = (last.get(key) or "") + value
            elif value is not None:
                last[key] = value
    else:
        blocks.append(dict(piece))

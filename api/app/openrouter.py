"""The only place that talks to OpenRouter.

OpenRouter is one API in front of many AI models. We use three of its services:
  embeddings  turn text into numbers          (OpenRouterEmbedder)
  rerank      score how well texts match      (OpenRouterReranker)
  chat        talk to a language model        (OpenRouterChat)

All three share OpenRouterClient, which handles the API key, the privacy
setting, and retrying when the service is briefly overloaded.
"""

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import httpx

BASE_URL = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
RERANK_MODEL = "cohere/rerank-5-fast"
CHAT_MODEL = "anthropic/claude-haiku-5.5"

# HTTP codes worth retrying: "too many requests" and "server trouble".
# Anything else (a bad key, a bad request) would fail the same way again.
RETRY_STATUS = {429, 500, 502, 503, 504, 529}


class OpenRouterError(Exception):
    pass


class OpenRouterClient:
    """Shared request handling: key, privacy setting, retries."""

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
        self._sleep = sleep  # a parameter so tests do not really wait
        self.calls = 0  # successful requests, so scripts can report API calls

    # --- the pieces both kinds of request share ------------------------------

    def _prepare(self, body: dict) -> tuple[dict, dict]:
        """Returns (body, headers) ready to send."""
        if not self._api_key:
            raise OpenRouterError("OPENROUTER_API_KEY is not set (see .env)")
        # data_collection=deny: only providers that do not keep or train on our data.
        body = {**body, "provider": {"data_collection": "deny"}}
        return body, {"Authorization": f"Bearer {self._api_key}"}

    def _wait_before_retry(self, attempt: int) -> None:
        """Wait 1 s, then 2 s, then 4 s ... (not after the last attempt)."""
        if attempt < self._attempts:
            self._sleep(2 ** (attempt - 1))

    def _give_up(self, failure: str) -> OpenRouterError:
        return OpenRouterError(f"gave up after {self._attempts} attempts, last: {failure}")

    # --- a normal request: send, get the whole answer back -------------------

    def _post(self, path: str, body: dict) -> dict:
        body, headers = self._prepare(body)
        failure = ""
        for attempt in range(1, self._attempts + 1):
            try:
                response = self._client.post(BASE_URL + path, json=body, headers=headers)
            except httpx.TransportError as error:
                failure = f"network error: {error}"  # no connection: retry
            else:
                if response.status_code == 200:
                    self.calls += 1
                    return response.json()
                failure = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in RETRY_STATUS:
                    raise OpenRouterError(failure)
            self._wait_before_retry(attempt)
        raise self._give_up(failure)

    # --- a streaming request: pieces arrive while the model is still writing -

    def _stream(self, path: str, body: dict) -> Iterator[dict]:
        """Yield the chunks of a server-sent-events response.

        Retries only until the first chunk arrives. After that, a failure cannot
        be retried: the caller has already seen part of the answer.
        """
        body, headers = self._prepare({**body, "stream": True})
        started = False  # has the caller received any chunk yet?
        failure = ""
        for attempt in range(1, self._attempts + 1):
            try:
                with self._client.stream(
                    "POST", BASE_URL + path, json=body, headers=headers
                ) as response:
                    if response.status_code == 200:
                        self.calls += 1
                        for line in response.iter_lines():
                            if not line.startswith("data:"):  # ": ..." lines just keep it alive
                                continue
                            data = line[5:].strip()
                            if data == "[DONE]":
                                return
                            chunk = json.loads(data)
                            if "error" in chunk:  # failures after HTTP 200 arrive in the stream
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
            self._wait_before_retry(attempt)
        raise self._give_up(failure)


# --- embeddings --------------------------------------------------------------


class OpenRouterEmbedder(OpenRouterClient):
    model = EMBEDDING_MODEL

    def __init__(self, api_key: str, batch_size: int = 64, **kwargs):
        super().__init__(api_key, **kwargs)
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        """One vector per text, in order. Sent in batches of 64: one request per
        text would be slow, and one request for thousands would be too big."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self._batch_size]))
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        data = self._post("/embeddings", {"model": self.model, "input": batch}).get("data")
        if not data or len(data) != len(batch):
            raise OpenRouterError("embeddings response does not match the request")
        # Each item says which input it belongs to; do not assume the order.
        return [item["embedding"] for item in sorted(data, key=lambda item: item["index"])]


# --- reranking ---------------------------------------------------------------


class OpenRouterReranker(OpenRouterClient):
    model = RERANK_MODEL

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
        """(position in `documents`, relevance score), most relevant first."""
        results = self._post(
            "/rerank",
            {"model": self.model, "query": query, "documents": documents, "top_n": top_n},
        ).get("results")

        # Do not trust the response blindly: a bad index would pick the wrong chunk.
        order = [item.get("index") for item in results or []]
        valid_positions = all(isinstance(i, int) and 0 <= i < len(documents) for i in order)
        if not order or len(set(order)) != len(order) or not valid_positions:
            raise OpenRouterError("rerank response does not match the request")
        scores = [item.get("relevance_score") for item in results]
        if not all(isinstance(score, (int, float)) for score in scores):
            raise OpenRouterError("rerank response has no scores")
        return list(zip(order, scores))


# --- chat --------------------------------------------------------------------


@dataclass(frozen=True)
class ChatReply:
    message: dict  # as returned, so reasoning_details survive the next turn
    usage: dict  # token counts and cost

    @property
    def tool_calls(self) -> list[dict]:
        return self.message.get("tool_calls") or []

    @property
    def text(self) -> str:
        return (self.message.get("content") or "").strip()


class OpenRouterChat(OpenRouterClient):
    model = CHAT_MODEL

    def _chat_body(self, messages: list[dict], tools: list[dict], tool_choice: str | dict) -> dict:
        return {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": 1000,
        }

    def chat(
        self, messages: list[dict], tools: list[dict], tool_choice: str | dict = "auto"
    ) -> ChatReply:
        """Send the conversation, wait for the whole reply. (The app uses stream() instead.)"""
        data = self._post("/chat/completions", self._chat_body(messages, tools, tool_choice))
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
        """Like chat(), but calls on_text with each piece of text as it arrives.

        The reply comes in many small chunks ("deltas"). We hand text on at once
        and collect the rest (tool calls, reasoning) until the model finishes.
        """
        text: list[str] = []
        tool_calls: dict[int, dict] = {}  # position -> call being assembled
        reasoning: list[dict] = []
        usage: dict = {}
        finished = False

        body = self._chat_body(messages, tools, tool_choice)
        for chunk in self._stream("/chat/completions", body):
            usage = chunk.get("usage") or usage
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}

            if piece := delta.get("content"):
                text.append(piece)
                on_text(piece)
            for part in delta.get("tool_calls") or []:
                add_tool_call_piece(tool_calls, part)
            for detail in delta.get("reasoning_details") or []:
                merge_reasoning(reasoning, detail)
            finished = finished or bool(choice.get("finish_reason"))

        if not finished:
            raise OpenRouterError("the stream ended without finishing")

        message: dict = {"role": "assistant", "content": "".join(text) or None}
        if tool_calls:
            message["tool_calls"] = [tool_calls[index] for index in sorted(tool_calls)]
        if reasoning:
            message["reasoning_details"] = reasoning
        return ChatReply(message, usage)


def add_tool_call_piece(calls: dict[int, dict], part: dict) -> None:
    """A tool call arrives in fragments: first its id and name, then its
    arguments a few characters at a time. Stick them together by position."""
    call = calls.setdefault(
        part.get("index", 0),
        {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
    )
    function = part.get("function") or {}
    call["id"] = part.get("id") or call["id"]
    call["function"]["name"] = function.get("name") or call["function"]["name"]
    call["function"]["arguments"] += function.get("arguments") or ""


def merge_reasoning(blocks: list[dict], piece: dict) -> None:
    """Streamed reasoning also arrives in fragments that must be rejoined, and
    must be sent back unchanged on the next turn or the model rejects it."""
    last = blocks[-1] if blocks else None
    same_block = last and (last.get("index"), last.get("type")) == (
        piece.get("index"),
        piece.get("type"),
    )
    if not same_block:
        blocks.append(dict(piece))
        return
    for key, value in piece.items():
        if key in ("text", "summary", "data") and value:
            last[key] = (last.get(key) or "") + value  # text fragments are joined
        elif value is not None:
            last[key] = value

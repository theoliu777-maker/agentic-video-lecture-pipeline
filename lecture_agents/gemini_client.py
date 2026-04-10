from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

T = TypeVar("T")

# 503 / transient overload: wait longer between tries (seconds, then cap).
_RETRY_SLEEP_S = [5, 10, 20, 40, 60, 90, 120, 120, 180, 180]


def _call_with_retries(label: str, fn: Callable[[], T]) -> T:
    last: BaseException | None = None
    for i, delay in enumerate(_RETRY_SLEEP_S):
        try:
            return fn()
        except genai_errors.ServerError as exc:
            last = exc
            print(
                f"[gemini retry] {label}: HTTP {getattr(exc, 'code', '?')} "
                f"({getattr(exc, 'status', '')}) — waiting {delay}s "
                f"(attempt {i + 1}/{len(_RETRY_SLEEP_S)})"
            )
            time.sleep(delay)
        except genai_errors.ClientError as exc:
            last = exc
            code = getattr(exc, "code", None)
            if code == 429:
                print(
                    f"[gemini retry] {label}: HTTP 429 — waiting {delay}s "
                    f"(attempt {i + 1}/{len(_RETRY_SLEEP_S)})"
                )
                time.sleep(delay)
                continue
            raise
    assert last is not None
    raise last


@dataclass(frozen=True)
class GeminiModels:
    text: str
    vision: str


class Gemini:
    def __init__(
        self,
        api_key: str,
        models: GeminiModels,
        *,
        fallback_text: Sequence[str] = (),
        fallback_vision: Sequence[str] = (),
    ):
        self._client = genai.Client(api_key=api_key)
        self._models = models
        self._fallback_text = tuple(fallback_text)
        self._fallback_vision = tuple(fallback_vision)

    @property
    def models(self) -> GeminiModels:
        return self._models

    def _model_chain(self, primary: str, fallbacks: Sequence[str]) -> list[str]:
        out: list[str] = []
        for m in (primary, *fallbacks):
            if m and m not in out:
                out.append(m)
        return out

    def generate_text(
        self,
        *,
        prompt: str,
        model: str | None = None,
        json_output: bool = False,
    ) -> str:
        primary = model or self._models.text
        chain = self._model_chain(primary, self._fallback_text)
        config = (
            genai_types.GenerateContentConfig(response_mime_type="application/json")
            if json_output
            else None
        )

        last_exc: BaseException | None = None
        for m in chain:
            def make_call(mid: str = m) -> Callable[[], str]:
                def call() -> str:
                    if config is not None:
                        resp = self._client.models.generate_content(
                            model=mid, contents=prompt, config=config
                        )
                    else:
                        resp = self._client.models.generate_content(
                            model=mid, contents=prompt
                        )
                    return (resp.text or "").strip()

                return call

            try:
                return _call_with_retries(f"generate_text({m})", make_call())
            except genai_errors.ServerError as exc:
                last_exc = exc
                if m != chain[-1]:
                    print(
                        f"[gemini] {m} still unavailable (HTTP {getattr(exc, 'code', '?')}); "
                        "trying next model in GEMINI_MODEL_FALLBACK_TEXT..."
                    )
                continue
        assert last_exc is not None
        raise last_exc

    def generate_vision(
        self,
        *,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        json_output: bool = False,
    ) -> str:
        primary = self._models.vision
        chain = self._model_chain(primary, self._fallback_vision)
        contents = [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": image_bytes}},
                ],
            }
        ]
        config = (
            genai_types.GenerateContentConfig(response_mime_type="application/json")
            if json_output
            else None
        )

        last_exc: BaseException | None = None
        for m in chain:
            def make_call(mid: str = m) -> Callable[[], str]:
                def call() -> str:
                    if config is not None:
                        resp = self._client.models.generate_content(
                            model=mid, contents=contents, config=config
                        )
                    else:
                        resp = self._client.models.generate_content(
                            model=mid, contents=contents
                        )
                    return (resp.text or "").strip()

                return call

            try:
                return _call_with_retries(f"generate_vision({m})", make_call())
            except genai_errors.ServerError as exc:
                last_exc = exc
                if m != chain[-1]:
                    print(
                        f"[gemini] {m} still unavailable (HTTP {getattr(exc, 'code', '?')}); "
                        "trying next model in GEMINI_MODEL_FALLBACK_VISION..."
                    )
                continue
        assert last_exc is not None
        raise last_exc

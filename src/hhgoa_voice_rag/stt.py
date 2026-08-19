from __future__ import annotations

import os

from .models import TranscriptResult
from .telemetry import ns_to_ms, now_ns


class OfflineTextSTT:
    provider = "offline-text"

    async def transcribe(self, audio_bytes: bytes) -> TranscriptResult:
        start = now_ns()
        try:
            text = audio_bytes.decode("utf-8").strip()
        except UnicodeDecodeError as exc:
            raise ValueError("OfflineTextSTT expects UTF-8 encoded text bytes") from exc
        return TranscriptResult(
            text=text,
            provider=self.provider,
            latency_ms=ns_to_ms(now_ns() - start),
            metadata={"mode": "offline"},
        )


class SarvamStreamingSTT:
    """Sarvam speech-to-text-translate adapter (default model ``saaras:v3``).

    ``saaras`` transcribes *and* translates to English while returning the detected
    source ``language_code``. That pairs well with multilingual-e5: the English
    transcript still retrieves Hindi/Marathi passages cross-lingually, and the
    detected language routes the query to the right per-language index.

    Model is overridable via ``SARVAM_STT_MODEL`` (e.g. ``saaras:v2.5``); language
    detection can be disabled by ``ElevenLabs``-style callers by ignoring metadata.
    """

    provider = "sarvam"
    endpoint = "https://api.sarvam.ai/speech-to-text-translate"

    def __init__(self, api_key: str | None = None, model: str | None = None) -> None:
        self.api_key = api_key or os.environ.get("SARVAM_API_KEY")
        if not self.api_key:
            raise ValueError("SARVAM_API_KEY is required for Sarvam STT")
        self.model = model or os.environ.get("SARVAM_STT_MODEL", "saaras:v3")

    @staticmethod
    def _normalize_language(language_code: str | None) -> str | None:
        if not language_code:
            return None
        return language_code.strip().lower().split("-")[0] or None

    async def transcribe(self, audio_bytes: bytes) -> TranscriptResult:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover - serve-only dependency
            raise RuntimeError("Install httpx to use SarvamStreamingSTT") from exc

        start = now_ns()
        headers = {"api-subscription-key": self.api_key}
        files = {"file": ("audio.wav", audio_bytes, "audio/wav")}
        data = {"model": self.model}
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.endpoint, headers=headers, files=files, data=data, timeout=10.0
                )
                response.raise_for_status()
                payload = response.json()
        except Exception as exc:  # pragma: no cover - network boundary
            raise RuntimeError(f"Sarvam STT error: {exc}") from exc

        text = payload.get("transcript", "") or ""
        language_code = payload.get("language_code")
        return TranscriptResult(
            text=text,
            provider=self.provider,
            latency_ms=ns_to_ms(now_ns() - start),
            metadata={
                "model": self.model,
                "language_code": language_code,
                "language": self._normalize_language(language_code),
            },
        )


class ElevenLabsStreamingSTT:
    provider = "elevenlabs"

    def __init__(self, api_key: str | None = None) -> None:
        import os
        self.api_key = api_key or os.environ.get("ELEVENLABS_API_KEY")
        if not self.api_key:
            raise ValueError("ELEVENLABS_API_KEY is required for ElevenLabs STT")

    async def transcribe(self, audio_bytes: bytes) -> TranscriptResult:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("Install httpx to use ElevenLabsStreamingSTT") from exc

        start = now_ns()
        url = "https://api.elevenlabs.io/v1/speech-to-text"
        headers = {"xi-api-key": self.api_key}
        
        files = {
            "file": ("audio.wav", audio_bytes, "audio/wav")
        }
        data = {
            "model_id": "scribe_v1"
        }
        
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(url, headers=headers, files=files, data=data, timeout=10.0)
                response.raise_for_status()
                text = response.json().get("text", "")
        except Exception as e:
            raise RuntimeError(f"ElevenLabs STT error: {str(e)}") from e

        return TranscriptResult(
            text=text,
            provider=self.provider,
            latency_ms=ns_to_ms(now_ns() - start),
            metadata={"model": "scribe_v1"},
        )


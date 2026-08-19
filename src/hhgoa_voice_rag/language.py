from __future__ import annotations

import re
from dataclasses import dataclass, field

# Devanagari covers both Hindi and Marathi; a few high-frequency Marathi function
# words disambiguate the two when the STT layer does not hand us a language tag.
DEVANAGARI_RE = re.compile(r"[ऀ-ॿ]")
MARATHI_MARKERS = (
    "आहे",
    "आणि",
    "नाही",
    "मला",
    "तुम्ही",
    "काय",
    "कसे",
    "मध्ये",
    "होते",
    " णे",
)

SUPPORTED = ("en", "hi", "mr")


@dataclass
class LanguageRouter:
    """Selects the per-language index for a query.

    Preference order: an explicit STT-detected language, then Devanagari script
    detection (with a small Marathi marker set to split hi/mr), else the default.
    """

    supported: tuple[str, ...] = SUPPORTED
    default: str = "en"

    def normalize(self, code: str | None) -> str | None:
        if not code:
            return None
        base = code.strip().lower().replace("_", "-").split("-")[0]
        return base if base in self.supported else None

    def route(self, text: str, stt_language: str | None = None) -> str:
        explicit = self.normalize(stt_language)
        if explicit:
            return explicit
        if DEVANAGARI_RE.search(text or ""):
            if "mr" in self.supported and any(marker in text for marker in MARATHI_MARKERS):
                return "mr"
            return "hi" if "hi" in self.supported else self.default
        return self.default

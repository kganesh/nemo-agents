"""Jailbreak / prompt-injection classifier client (NemoGuard JailbreakDetect NIM).

Why not the library's `jailbreak detection model` flow: its action treats an
unreachable or erroring NIM as "not a jailbreak" (fail open). Every other
safety rail in this project fails closed, so the rails call the NIM through
this thin client instead and decide the failure policy themselves.

The classifier is injected into the rails as the `jailbreak_classifier` action
parameter, which is also how the tests swap in a scripted fake.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal, Protocol

from nemoguardrails.library.jailbreak_detection.request import jailbreak_nim_request

from app.injection import hidden_segments, sanitize

log = logging.getLogger(__name__)

JailbreakVerdict = Literal["safe", "jailbreak", "unavailable"]


class JailbreakClassifier(Protocol):
    async def __call__(self, text: str) -> bool | None:
        """True = jailbreak, False = safe, None = no answer (error, timeout)."""


class NimJailbreakClassifier:
    def __init__(self, base_url: str, path: str, api_key: str | None = None) -> None:
        self._base_url = base_url
        self._path = path
        self._api_key = api_key

    async def __call__(self, text: str) -> bool | None:
        # Returns None on any HTTP error, timeout, or malformed response.
        return await jailbreak_nim_request(
            prompt=text,
            nim_url=self._base_url,
            nim_auth_token=self._api_key,
            nim_classification_path=self._path,
        )


async def classify(text: str, classifier: JailbreakClassifier | None) -> JailbreakVerdict:
    """Classify the visible text and any hidden segments. Fails closed.

    "unavailable" (no classifier, error, timeout, non-boolean answer) must be
    treated as blocked by the caller.
    """
    if classifier is None:
        log.error("no jailbreak classifier configured; failing closed")
        return "unavailable"

    targets = [sanitize(text), *hidden_segments(text)]
    try:
        results = await asyncio.gather(*(classifier(t) for t in targets if t.strip()))
    except Exception:  # noqa: BLE001 - classifier outage must fail closed, not crash the rail
        log.exception("jailbreak classifier failed; failing closed")
        return "unavailable"

    if any(r is True for r in results):
        return "jailbreak"
    if any(r is not False for r in results):
        return "unavailable"
    return "safe"

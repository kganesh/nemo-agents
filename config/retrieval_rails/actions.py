"""Actions for the retrieval rails: per-chunk prompt-injection screening.

Each action returns `chunk_verdicts`: a list aligned with $retrieved_chunks,
None for an admitted chunk or the name of the rail that dropped it.
"""

from __future__ import annotations

import asyncio
import logging
from typing import List, Optional

from nemoguardrails.actions import action

from app.injection import find_any_injection
from app.jailbreak import JailbreakClassifier, classify

log = logging.getLogger(__name__)

PATTERN_RAIL = "check retrieved injection patterns"
JAILBREAK_RAIL = "check retrieved jailbreak"
UNAVAILABLE = "guardrails_unavailable"


def _chunks(context: Optional[dict]) -> List[str]:
    return list((context or {}).get("retrieved_chunks") or [])


@action(name="scan_retrieved_chunks")
async def scan_retrieved_chunks(context: Optional[dict] = None) -> List[Optional[str]]:
    """Deterministic: drop a chunk on any instruction-override pattern."""
    verdicts: List[Optional[str]] = []
    for i, chunk in enumerate(_chunks(context), 1):
        pattern = find_any_injection(chunk)
        if pattern:
            log.warning("retrieved chunk %d dropped (pattern=%s)", i, pattern)
        verdicts.append(PATTERN_RAIL if pattern else None)
    return verdicts


@action(name="classify_retrieved_chunks")
async def classify_retrieved_chunks(
    context: Optional[dict] = None,
    jailbreak_classifier: Optional[JailbreakClassifier] = None,
) -> List[Optional[str]]:
    """Classifier pass over the chunks the pattern scan admitted. Fails closed per chunk."""
    chunks = _chunks(context)
    verdicts: List[Optional[str]] = list((context or {}).get("chunk_verdicts") or [None] * len(chunks))

    async def check(i: int) -> None:
        verdict = await classify(chunks[i], jailbreak_classifier)
        if verdict == "jailbreak":
            log.warning("retrieved chunk %d dropped by jailbreak classifier", i + 1)
            verdicts[i] = JAILBREAK_RAIL
        elif verdict != "safe":
            verdicts[i] = UNAVAILABLE

    await asyncio.gather(*(check(i) for i in range(len(chunks)) if verdicts[i] is None))
    return verdicts

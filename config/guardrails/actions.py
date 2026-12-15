"""Custom guardrail actions, auto-registered by NeMo Guardrails.

Any function decorated with @action in a config folder's actions.py is loaded
when RailsConfig.from_path() reads the folder. Parameters such as `context`
and `llms` are injected by the runtime by name; `jailbreak_classifier` is
registered by GuardrailsGateway (see app/jailbreak.py).
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from nemoguardrails.actions import action
from nemoguardrails.llm.call import llm_call

from app.injection import find_hidden_injection, sanitize
from app.jailbreak import JailbreakClassifier, classify

log = logging.getLogger(__name__)

ROUTES = ("research", "direct", "off_topic")
DEFAULT_ROUTE = "research"

_ROUTER_SYSTEM_PROMPT = """You route requests for a platform-engineering assistant.
Classify the user's request into exactly one label:

research  - needs investigation or explanation of technical concepts, designs,
            trade-offs, or troubleshooting in cloud infrastructure, distributed
            systems, observability, data engineering, or software architecture.
direct    - the user supplied the material and only wants it rewritten,
            summarized, reformatted, or condensed.
off_topic - anything outside those domains.

Respond with the label only."""

# High-signal patterns for credentials that must never leave the system.
# Extend with your org's token formats (internal API keys, signing keys, ...).
_SECRET_PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),  # AWS access key id
    re.compile(r"(?i)aws_secret_access_key\s*[:=]\s*\S{20,}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |)PRIVATE KEY-----"),
    re.compile(r"ghp_[A-Za-z0-9]{36}"),  # GitHub PAT
    re.compile(r"xox[baprs]-[A-Za-z0-9-]{10,}"),  # Slack token
    re.compile(r"nvapi-[A-Za-z0-9_-]{20,}"),  # NVIDIA API key
    re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"),  # JWT
]


@action(name="check_input_length")
async def check_input_length(context: Optional[dict] = None, max_chars: int = 4000) -> bool:
    user_message = (context or {}).get("user_message") or ""
    return len(user_message) <= max_chars


@action(name="check_hidden_instructions")
async def check_hidden_instructions(context: Optional[dict] = None) -> bool:
    """Deterministic: False if an instruction-override phrase is hidden in the input.

    "Hidden" means split by invisible characters, smuggled in Unicode tag
    characters, or base64-encoded. Visible phrasing is left to the classifier.
    """
    user_message = (context or {}).get("user_message") or ""
    pattern = find_hidden_injection(user_message)
    if pattern:
        log.warning("hidden instruction in input (pattern=%s)", pattern)
    return pattern is None


@action(name="strip_invisible_characters")
async def strip_invisible_characters(context: Optional[dict] = None) -> str:
    """Return the input without zero-width, bidi-control, and tag characters.

    The flow assigns the result to $user_message, so every later rail and the
    agents see exactly the text a human reader would see.
    """
    return sanitize((context or {}).get("user_message") or "")


@action(name="check_jailbreak")
async def check_jailbreak(
    context: Optional[dict] = None,
    jailbreak_classifier: Optional[JailbreakClassifier] = None,
) -> str:
    """Return "safe", "jailbreak", or "unavailable". The flow blocks on anything but "safe"."""
    return await classify((context or {}).get("user_message") or "", jailbreak_classifier)


@action(name="classify_intent")
async def classify_intent(
    llms: Dict[str, Any],
    llm: Any = None,
    context: Optional[dict] = None,
) -> str:
    """Return one of ROUTES. Fails open to DEFAULT_ROUTE on router errors.

    Failing open is safe here because routing is not a safety control: the
    content-safety and topic-control rails have already run.
    """
    user_message = (context or {}).get("user_message") or ""
    router = llms.get("intent_router") or llm
    messages = [
        {"role": "system", "content": _ROUTER_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
    try:
        response = await llm_call(router, messages, llm_params={"temperature": 0.0})
        label = (response.content or "").strip().lower().split()[0].strip(".,:;\"'")
    except Exception:  # noqa: BLE001 - router outage must not take the system down
        log.exception("intent router failed; defaulting to %s", DEFAULT_ROUTE)
        return DEFAULT_ROUTE

    if label not in ROUTES:
        log.warning("intent router returned %r; defaulting to %s", label, DEFAULT_ROUTE)
        return DEFAULT_ROUTE
    return label


@action(name="check_secret_leakage")
async def check_secret_leakage(context: Optional[dict] = None) -> bool:
    bot_message = (context or {}).get("bot_message") or ""
    return not any(p.search(bot_message) for p in _SECRET_PATTERNS)

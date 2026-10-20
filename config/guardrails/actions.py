"""Custom guardrail actions, auto-registered by NeMo Guardrails.

Any function decorated with @action in a config folder's actions.py is loaded
when RailsConfig.from_path() reads the folder. Parameters such as `context`
and `llms` are injected by the runtime by name.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, Optional

from nemoguardrails.actions import action
from nemoguardrails.llm.call import llm_call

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

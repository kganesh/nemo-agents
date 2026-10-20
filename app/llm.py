"""Model factory for agent LLMs (NVIDIA NIM via langchain-nvidia-ai-endpoints)."""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_nvidia_ai_endpoints import ChatNVIDIA

from app.settings import Settings


def build_chat_model(
    settings: Settings,
    model: str,
    *,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> BaseChatModel:
    """ChatNVIDIA works against both the hosted catalog and self-hosted NIMs.

    With `base_url` set, requests go to your NIM container's OpenAI-compatible
    endpoint; otherwise they go to integrate.api.nvidia.com.
    """
    kwargs: dict = {"model": model, "temperature": temperature, "max_tokens": max_tokens}
    if settings.agent_llm_base_url:
        kwargs["base_url"] = settings.agent_llm_base_url
    if settings.nvidia_api_key:
        kwargs["api_key"] = settings.nvidia_api_key.get_secret_value()
    return ChatNVIDIA(**kwargs)

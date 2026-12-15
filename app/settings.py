"""Runtime settings, loaded from environment variables (12-factor style).

Every endpoint is overridable so the same image runs against NVIDIA's hosted
API catalog in dev and self-hosted NIM containers in prod.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Auth for build.nvidia.com. Not needed for self-hosted NIMs without auth.
    nvidia_api_key: SecretStr | None = None

    # --- Agent models (LangGraph nodes) -----------------------------------
    research_model: str = "meta/llama-3.3-70b-instruct"
    synthesizer_model: str = "meta/llama-3.3-70b-instruct"
    # e.g. http://llm-nim:8000/v1 for a self-hosted NIM. None = hosted catalog.
    agent_llm_base_url: str | None = None

    # --- Guardrails ---------------------------------------------------------
    guardrails_config_path: Path = ROOT / "config" / "guardrails"
    # Per-model base_url overrides, keyed by the model `type` in config.yml.
    main_guard_base_url: str | None = None
    intent_router_base_url: str | None = None
    content_safety_base_url: str | None = None
    topic_control_base_url: str | None = None

    # --- Prompt-injection defenses -----------------------------------------
    # Rails for retrieved chunks (retriever -> ResearchAgent boundary).
    retrieval_rails_config_path: Path = ROOT / "config" / "retrieval_rails"
    # NemoGuard JailbreakDetect NIM. Default = hosted catalog; for a self-hosted
    # NIM set e.g. JAILBREAK_DETECT_BASE_URL=http://jailbreak-nim:8000 and
    # JAILBREAK_DETECT_PATH=/v1/classify.
    jailbreak_detect_base_url: str = "https://ai.api.nvidia.com"
    jailbreak_detect_path: str = "/v1/security/nvidia/nemoguard-jailbreak-detect"
    retrieval_top_k: int = Field(default=5, ge=1, le=20)

    # --- Orchestration ------------------------------------------------------
    max_research_attempts: int = Field(default=2, ge=1, le=5)
    agent_timeout_s: float = Field(default=60.0, gt=0)
    guard_timeout_s: float = Field(default=15.0, gt=0)

    log_level: str = "INFO"

    def guard_base_url_overrides(self) -> dict[str, str]:
        overrides = {
            "main": self.main_guard_base_url,
            "intent_router": self.intent_router_base_url,
            "content_safety": self.content_safety_base_url,
            "topic_control": self.topic_control_base_url,
        }
        return {k: v for k, v in overrides.items() if v}


@lru_cache
def get_settings() -> Settings:
    return Settings()

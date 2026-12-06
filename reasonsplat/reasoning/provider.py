"""Unified provider abstraction for VLM and LLM API calls.

Provides:
    - ProviderConfig: dataclass for provider settings.
    - load_api_keys(): read provider credentials from environment variables.
    - vlm_call_* / llm_call_*: provider-specific vision and text calls.
    - get_vlm_provider / get_llm_provider: dispatch lookup.
"""

import hashlib
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

from openai import OpenAI, RateLimitError


# ── Provider configs ────────────────────────────────────────────────────────


@dataclass
class ProviderConfig:
    """Configuration for a single VLM/LLM provider."""

    api_key_names: list[str]  # key names in load_api_keys() result
    api_base: str
    default_model: str
    default_timeout: int


KIMI_CONFIG = ProviderConfig(
    api_key_names=["KIMI_API_KEY"],
    api_base="https://api.moonshot.cn/v1",
    default_model="kimi-k2.6",
    default_timeout=300,
)

QWEN_CONFIG = ProviderConfig(
    api_key_names=["QWEN_API_KEY", "DASHSCOPE_API_KEY"],
    api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    default_model="qwen3.7-plus",
    default_timeout=300,
)

QWEN3_8_FLASH_CONFIG = ProviderConfig(
    api_key_names=["QWEN_API_KEY", "DASHSCOPE_API_KEY"],
    api_base="https://dashscope.aliyuncs.com/compatible-mode/v1",
    default_model="qwen3.8-flash",
    default_timeout=300,
)

DEEPSEEK_CONFIG = ProviderConfig(
    api_key_names=["DEEPSEEK_API_KEY"],
    api_base="https://api.deepseek.com/v1",
    default_model="deepseek-v4-pro",
    default_timeout=120,
)

DEEPSEEK_FLASH_CONFIG = ProviderConfig(
    api_key_names=["DEEPSEEK_API_KEY"],
    api_base="https://api.deepseek.com/v1",
    # Official API name for DeepSeek-V4.1-Flash-1017.
    default_model="deepseek-flash",
    default_timeout=120,
)

# Map short provider name → config
PROVIDER_CONFIGS: dict[str, ProviderConfig] = {
    "kimi": KIMI_CONFIG,
    "qwen": QWEN_CONFIG,
    "qwen3.8-flash": QWEN3_8_FLASH_CONFIG,
    "deepseek": DEEPSEEK_CONFIG,
    "deepseek-flash": DEEPSEEK_FLASH_CONFIG,
}


# ── API key loading ────────────────────────────────────────────────────────


def load_api_keys() -> dict[str, str]:
    """Load provider credentials from environment variables.

    Only non-empty values for registered provider credentials are returned.
    Missing credentials are reported lazily by the provider-specific call.
    """
    keys: dict[str, str] = {}

    known_keys: set[str] = set()
    for cfg in PROVIDER_CONFIGS.values():
        known_keys.update(cfg.api_key_names)
    for name in known_keys:
        env_val = os.environ.get(name, "")
        if env_val:
            keys[name] = env_val

    return keys


# ── OpenAPI client cache ───────────────────────────────────────────────────


_clients: dict[str, OpenAI] = {}

# Number of automatic retries for rate-limited (429) requests.
# Kimi free tier has 20 RPM — retries help smooth over brief bursts.
_MAX_RETRIES = 5


def _get_openai_client(api_key: str, base_url: str) -> OpenAI:
    """Return a cached OpenAI client for the given endpoint."""
    key_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    cache_key = f"{base_url}::{key_digest}"
    if cache_key not in _clients:
        _clients[cache_key] = OpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=_MAX_RETRIES,
        )
    return _clients[cache_key]


# ── VLM provider functions ─────────────────────────────────────────────────


def vlm_call_kimi(
    images: list[dict[str, Any]],
    prompt: str,
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
) -> str:
    """Call Kimi K2.6 VLM (vision + language).

    Args:
        images: List of ``{"type": "image_url", "image_url": {"url": data_uri}}``.
        prompt: Text prompt appended after images.
        keys: API keys dict (must contain KIMI_API_KEY).
        model: Model name override (default: ``kimi-k2.6``).
        timeout: Request timeout in seconds.

    Returns:
        Raw response text.
    """
    api_key = keys.get("KIMI_API_KEY", "")
    if not api_key:
        raise RuntimeError("KIMI_API_KEY not found. Set the environment variable.")

    client = _get_openai_client(api_key, KIMI_CONFIG.api_base)
    messages = [{"role": "user", "content": images + [{"type": "text", "text": prompt}]}]

    response = client.chat.completions.create(
        model=model or KIMI_CONFIG.default_model,
        messages=messages,
        extra_body={"thinking": {"type": "disabled"}},
        timeout=timeout or KIMI_CONFIG.default_timeout,
    )
    return response.choices[0].message.content.strip()


def _vlm_call_qwen(
    images: list[dict[str, Any]],
    prompt: str,
    keys: dict[str, str],
    config: ProviderConfig,
    model: str | None = None,
    timeout: int | None = None,
    enable_thinking: bool | None = None,
) -> str:
    """Call a Qwen vision-language model via the DashScope compatible API."""
    api_key = _resolve_qwen_key(keys)
    content: list[dict[str, Any]] = list(images)
    content.append({"type": "text", "text": prompt})

    client = _get_openai_client(api_key, config.api_base)
    extra_kwargs: dict[str, Any] = {}
    if enable_thinking is not None:
        extra_kwargs["extra_body"] = {"enable_thinking": enable_thinking}
    response = client.chat.completions.create(
        model=model or config.default_model,
        messages=[{"role": "user", "content": content}],
        timeout=timeout or config.default_timeout,
        **extra_kwargs,
    )
    return response.choices[0].message.content.strip()


def vlm_call_qwen(
    images: list[dict[str, Any]],
    prompt: str,
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
) -> str:
    """Call Qwen-VL via DashScope OpenAI-compatible endpoint.

    Args:
        images: List of ``{"type": "image_url", "image_url": {"url": data_uri}}``.
        prompt: Text prompt appended after images.
        keys: API keys dict (must contain QWEN_API_KEY or DASHSCOPE_API_KEY).
        model: Model name override (default: ``qwen3.7-plus``).
        timeout: Request timeout in seconds.

    Returns:
        Raw response text.
    """
    return _vlm_call_qwen(
        images, prompt, keys, QWEN_CONFIG, model=model, timeout=timeout
    )


def vlm_call_qwen3_8_flash(
    images: list[dict[str, Any]],
    prompt: str,
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
) -> str:
    """Call Qwen3.8-Flash with image input.

    Thinking is explicitly disabled so VLM catalog generation remains a
    single visual-recognition pass, consistent with the other VLM providers.
    """
    return _vlm_call_qwen(
        images,
        prompt,
        keys,
        QWEN3_8_FLASH_CONFIG,
        model=model,
        timeout=timeout,
        enable_thinking=False,
    )


def vlm_call_deepseek_flash(
    images: list[dict[str, Any]],
    prompt: str,
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
) -> str:
    """Call DeepSeek-V4.1-Flash-1017 with image and text inputs.

    The official API model ID is ``deepseek-flash``. Thinking is disabled for
    catalog generation to keep visual recognition a single, focused pass.

    Args:
        images: List of ``{"type": "image_url", "image_url": {"url": data_uri}}``.
        prompt: Text prompt appended after images.
        keys: API keys dict (must contain DEEPSEEK_API_KEY).
        model: Model name override (default: ``deepseek-flash``).
        timeout: Request timeout in seconds.

    Returns:
        Raw response text.
    """
    api_key = keys.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not found. Set the environment variable.")

    client = _get_openai_client(api_key, DEEPSEEK_FLASH_CONFIG.api_base)
    messages = [
        {
            "role": "user",
            "content": images + [{"type": "text", "text": prompt}],
        }
    ]
    response = client.chat.completions.create(
        model=model or DEEPSEEK_FLASH_CONFIG.default_model,
        messages=messages,
        extra_body={"thinking": {"type": "disabled"}},
        timeout=timeout or DEEPSEEK_FLASH_CONFIG.default_timeout,
    )
    return response.choices[0].message.content.strip()


# ── LLM provider functions ─────────────────────────────────────────────────


def llm_call_kimi(
    messages: list[dict[str, str]],
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> str:
    """Call Kimi K2.6 text-only LLM.

    Args:
        messages: OpenAI-format message list (e.g. system + user).
        keys: API keys dict (must contain KIMI_API_KEY).
        model: Model name override (default: ``kimi-k2.6``).
        timeout: Request timeout in seconds.
        enable_reasoning: Enable chain-of-thought reasoning.  Kimi uses
            ``extra_body["thinking"]`` for this (default: ``False``).

    Returns:
        Raw response text.
    """
    api_key = keys.get("KIMI_API_KEY", "")
    if not api_key:
        raise RuntimeError("KIMI_API_KEY not found.")

    client = _get_openai_client(api_key, KIMI_CONFIG.api_base)
    # Kimi free tier has 20 RPM — retry with increasing waits to
    # ride through the 60-second rate-limit window.
    max_attempts = 5
    base_wait = 10  # seconds
    for attempt in range(max_attempts):
        try:
            # Kimi controls thinking via extra_body — enabled or disabled
            thinking_mode = "enabled" if enable_reasoning else "disabled"
            response = client.chat.completions.create(
                model=model or KIMI_CONFIG.default_model,
                messages=messages,
                temperature=0.6,
                extra_body={"thinking": {"type": thinking_mode}},
                timeout=timeout or KIMI_CONFIG.default_timeout,
            )
            return response.choices[0].message.content.strip()
        except RateLimitError:
            if attempt < max_attempts - 1:
                wait = base_wait * (2**attempt)  # 10, 20, 40, 80 s
                print(f"  ⏳ Rate limited, retrying in {wait}s... "
                      f"(attempt {attempt + 2}/{max_attempts})")
                time.sleep(wait)
                continue
            raise


def _llm_call_qwen(
    messages: list[dict[str, str]],
    keys: dict[str, str],
    config: ProviderConfig,
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> str:
    """Call a Qwen text model via the DashScope compatible API."""
    api_key = _resolve_qwen_key(keys)
    client = _get_openai_client(api_key, config.api_base)
    extra_kwargs: dict[str, Any] = {}
    extra_kwargs["extra_body"] = {"enable_thinking": enable_reasoning}
    response = client.chat.completions.create(
        model=model or config.default_model,
        messages=messages,
        temperature=0,
        timeout=timeout or config.default_timeout,
        **extra_kwargs,
    )
    return response.choices[0].message.content.strip()


def llm_call_qwen(
    messages: list[dict[str, str]],
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> str:
    """Call Qwen text-only LLM via DashScope.

    Args:
        messages: OpenAI-format message list.
        keys: API keys dict.
        model: Model name override (default: ``qwen3.7-plus``).
        timeout: Request timeout.
        enable_reasoning: Enable chain-of-thought reasoning via
            ``extra_body["enable_thinking"]`` (DashScope parameter).
            Default: ``False``.

    Returns:
        Raw response text.
    """
    return _llm_call_qwen(
        messages,
        keys,
        QWEN_CONFIG,
        model=model,
        timeout=timeout,
        enable_reasoning=enable_reasoning,
    )


def llm_call_qwen3_8_flash(
    messages: list[dict[str, str]],
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> str:
    """Call Qwen3.8-Flash as a text-only spatial-reasoning LLM."""
    return _llm_call_qwen(
        messages,
        keys,
        QWEN3_8_FLASH_CONFIG,
        model=model,
        timeout=timeout,
        enable_reasoning=enable_reasoning,
    )


def llm_call_deepseek(
    messages: list[dict[str, str]],
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> str:
    """Call DeepSeek text-only LLM via OpenAI client.

    Args:
        messages: OpenAI-format message list.
        keys: API keys dict.
        model: Model name override (default: ``deepseek-v4-pro``).
        timeout: Request timeout.
        enable_reasoning: Enable chain-of-thought reasoning.
            DeepSeek uses ``extra_body["thinking"]`` + ``reasoning_effort``
            (default: ``False``).

    Returns:
        Raw response text.
    """
    api_key = keys.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY not found.")

    client = _get_openai_client(api_key, DEEPSEEK_CONFIG.api_base)
    # DeepSeek defaults to thinking ON — when the user wants it OFF
    # we must explicitly disable it.
    extra_kwargs: dict[str, Any] = {}
    if enable_reasoning:
        extra_kwargs["reasoning_effort"] = "high"
        extra_kwargs["extra_body"] = {"thinking": {"type": "enabled"}}
    else:
        extra_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    response = client.chat.completions.create(
        model=model or DEEPSEEK_CONFIG.default_model,
        messages=messages,
        temperature=0,
        timeout=timeout or DEEPSEEK_CONFIG.default_timeout,
        **extra_kwargs,
    )
    return response.choices[0].message.content.strip()


def llm_call_deepseek_flash(
    messages: list[dict[str, str]],
    keys: dict[str, str],
    model: str | None = None,
    timeout: int | None = None,
    enable_reasoning: bool = False,
) -> str:
    """DeepSeek-V4.1-Flash-1017 text-only LLM.

    Thin wrapper around :func:`llm_call_deepseek` with the flash model.
    """
    return llm_call_deepseek(
        messages, keys,
        model=model or DEEPSEEK_FLASH_CONFIG.default_model,
        timeout=timeout,
        enable_reasoning=enable_reasoning,
    )


# ── Dispatch lookup ────────────────────────────────────────────────────────


VLM_PROVIDERS: dict[str, Callable] = {
    "kimi": vlm_call_kimi,
    "qwen": vlm_call_qwen,
    "qwen3.8-flash": vlm_call_qwen3_8_flash,
    "deepseek-flash": vlm_call_deepseek_flash,
}

LLM_PROVIDERS: dict[str, Callable] = {
    "kimi": llm_call_kimi,
    "qwen": llm_call_qwen,
    "qwen3.8-flash": llm_call_qwen3_8_flash,
    "deepseek": llm_call_deepseek,
    "deepseek-flash": llm_call_deepseek_flash,
}


def get_vlm_provider(name: str) -> Callable:
    """Look up a VLM provider function by name."""
    if name not in VLM_PROVIDERS:
        raise ValueError(
            f"Unknown VLM provider: {name!r}. "
            f"Options: {list(VLM_PROVIDERS.keys())}"
        )
    return VLM_PROVIDERS[name]


def get_llm_provider(name: str) -> Callable:
    """Look up an LLM provider function by name."""
    if name not in LLM_PROVIDERS:
        raise ValueError(
            f"Unknown LLM provider: {name!r}. "
            f"Options: {list(LLM_PROVIDERS.keys())}"
        )
    return LLM_PROVIDERS[name]


# ── Helpers ─────────────────────────────────────────────────────────────────


def _resolve_qwen_key(keys: dict[str, str]) -> str:
    """Try QWEN_API_KEY, then DASHSCOPE_API_KEY."""
    for name in QWEN_CONFIG.api_key_names:
        val = keys.get(name, "")
        if val:
            return val
    raise RuntimeError(
        f"Qwen API key not found. Needed one of: {QWEN_CONFIG.api_key_names}. "
        "Set the corresponding environment variable."
    )

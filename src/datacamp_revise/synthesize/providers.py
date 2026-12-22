from __future__ import annotations

import base64
import os
from dataclasses import dataclass
from typing import Iterable, Protocol


@dataclass(frozen=True)
class ImageInput:
    data: bytes
    mime_type: str = "image/png"


class TextProvider(Protocol):
    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
    ) -> str: ...


class GeminiProvider:
    def __init__(self, api_key: str):
        from google import genai

        self._client = genai.Client(api_key=api_key)

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
    ) -> str:
        contents: list[object] = [prompt]
        for image in images:
            contents.append(
                {
                    "inline_data": {
                        "mime_type": image.mime_type,
                        "data": image.data,
                    }
                }
            )

        config: dict = {
            "response_mime_type": "application/json",
            "temperature": temperature,
        }
        if response_schema is not None:
            config["response_schema"] = response_schema

        response = self._client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Provider returned no text")
        return text


class OpenAICompatibleProvider:
    def __init__(self, api_key: str, base_url: str | None = None):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI-compatible providers require the 'openai' package"
            ) from exc

        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
    ) -> str:
        content: list[dict] = [{"type": "text", "text": prompt}]
        for image in images:
            encoded = base64.b64encode(image.data).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image.mime_type};base64,{encoded}"},
                }
            )

        response = self._client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        text = response.choices[0].message.content
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Provider returned no text")
        return text


class AnthropicProvider:
    def __init__(self, api_key: str, base_url: str = "https://api.anthropic.com"):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
    ) -> str:
        import httpx

        content: list[dict] = []
        for image in images:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": image.mime_type,
                        "data": base64.b64encode(image.data).decode("ascii"),
                    },
                }
            )
        content.append({"type": "text", "text": prompt})

        response = httpx.post(
            f"{self.base_url}/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": 4096,
                "temperature": temperature,
                "messages": [{"role": "user", "content": content}],
            },
            timeout=120,
        )
        response.raise_for_status()
        blocks = response.json().get("content", [])
        text = "".join(
            block.get("text", "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        if not text.strip():
            raise RuntimeError("Provider returned no text")
        return text


def _first_env(*names: str) -> str | None:
    for name in names:
        value = os.getenv(name)
        if value:
            return value
    return None


def create_text_provider(
    provider: str,
    *,
    api_key: str | None = None,
    base_url: str | None = None,
) -> TextProvider:
    provider = provider.strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "google": "gemini",
        "claude": "anthropic",
        "moonshot": "kimi",
        "deepseek": "deepseek",
        "openai": "openai",
    }
    provider = aliases.get(provider, provider)

    env_names = {
        "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        "openai": ("OPENAI_API_KEY",),
        "anthropic": ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY"),
        "deepseek": ("DEEPSEEK_API_KEY", "OPENAI_API_KEY"),
        "kimi": ("KIMI_API_KEY", "MOONSHOT_API_KEY", "OPENAI_API_KEY"),
    }
    key = api_key or _first_env(*(env_names.get(provider, ("OPENAI_API_KEY",))))
    if not key:
        names = " or ".join(env_names.get(provider, ("OPENAI_API_KEY",)))
        raise RuntimeError(f"Set {names} before running synthesis.")

    if provider == "gemini":
        return GeminiProvider(key)
    if provider == "anthropic":
        return AnthropicProvider(key, base_url or "https://api.anthropic.com")
    if provider == "deepseek":
        return OpenAICompatibleProvider(
            key,
            base_url or "https://api.deepseek.com",
        )
    if provider == "kimi":
        return OpenAICompatibleProvider(
            key,
            base_url or "https://api.moonshot.cn/v1",
        )
    if provider in {"openai", "openai_compatible"}:
        return OpenAICompatibleProvider(key, base_url)

    raise RuntimeError(
        f"Unsupported AI provider '{provider}'. "
        "Use gemini, openai, anthropic, deepseek, kimi, or openai_compatible."
    )

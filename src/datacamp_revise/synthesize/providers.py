"""Text-generation provider adapters for supported AI services."""
from __future__ import annotations

import base64
import copy
import json
import os
from dataclasses import dataclass
from typing import Any, Iterable, Protocol, cast


DEFAULT_MAX_OUTPUT_TOKENS = 32768
DEEPSEEK_MAX_OUTPUT_TOKENS = 8192
GPT_4O_MINI_MAX_OUTPUT_TOKENS = 16384


class OutputTruncated(RuntimeError):
    """Raised when a provider stops generation before the output is complete."""


def _effective_max_output_tokens(
    *,
    provider: str,
    model: str,
    requested: int,
    configured_limit: int | None,
) -> int:
    """Resolve the output-token limit for a provider and model."""
    if requested <= 0:
        raise ValueError("max_tokens must be greater than zero")

    limit = requested
    if configured_limit is not None:
        if configured_limit <= 0:
            raise ValueError("max_output_tokens must be greater than zero")
        limit = min(limit, configured_limit)

    model_lower = model.strip().lower()
    if provider == "deepseek":
        limit = min(limit, DEEPSEEK_MAX_OUTPUT_TOKENS)
    if provider == "openai" and "gpt-4o-mini" in model_lower:
        limit = min(limit, GPT_4O_MINI_MAX_OUTPUT_TOKENS)
    return limit


def resolve_effective_max_output_tokens(
    *,
    provider: str,
    model: str,
    requested: int,
    configured_limit: int | None,
) -> int:
    """Resolve the provider/model output limit for callers that build prompts."""
    return _effective_max_output_tokens(
        provider=provider,
        model=model,
        requested=requested,
        configured_limit=configured_limit,
    )


def _uses_max_completion_tokens(provider: str, model: str) -> bool:
    """Return whether a provider's model uses max_completion_tokens."""
    if provider != "openai":
        return False
    model_lower = model.strip().lower()
    return (
        model_lower.startswith(("o1", "o3", "o4"))
        or model_lower.startswith("gpt-")
        or model_lower.startswith("chatgpt")
    )


def _strict_json_schema(schema: dict) -> dict:
    """Return a provider-safe JSON schema with local refs inlined."""
    result = copy.deepcopy(schema)

    def make_nullable(node: dict) -> dict:
        nullable = copy.deepcopy(node)
        nullable.pop("default", None)
        if "anyOf" in nullable:
            any_of = nullable["anyOf"]
            if not isinstance(any_of, list):
                return nullable
            if not any(
                isinstance(option, dict) and "type" in option and option["type"] == "null"
                for option in any_of
            ):
                nullable["anyOf"] = [*any_of, {"type": "null"}]
        elif "type" in nullable:
            type_value = nullable["type"]
            if isinstance(type_value, list):
                if "null" not in type_value:
                    nullable["type"] = [*type_value, "null"]
            elif type_value != "null":
                return {"anyOf": [nullable, {"type": "null"}]}
        else:
            return {"anyOf": [nullable, {"type": "null"}]}
        return nullable

    def resolve_ref(ref: str) -> dict:
        if not ref.startswith("#/"):
            raise RuntimeError(
                "Provider response schemas cannot contain external $ref values"
            )
        current: object = result
        for segment in ref[2:].split("/"):
            segment = segment.replace("~1", "/").replace("~0", "~")
            if not isinstance(current, dict) or segment not in current:
                raise RuntimeError(
                    f"Provider response schema contains unresolved $ref: {ref}"
                )
            current = current[segment]
        if not isinstance(current, dict):
            raise RuntimeError(
                f"Provider response $ref does not target an object: {ref}"
            )
        return copy.deepcopy(current)

    def normalize(node: object, ref_stack: frozenset[str] = frozenset()) -> object:
        if isinstance(node, list):
            return [normalize(item, ref_stack) for item in node]
        if not isinstance(node, dict):
            return node

        normalized: dict = {}
        if "$ref" in node:
            ref = node["$ref"]
            if ref in ref_stack:
                raise RuntimeError(
                    f"Provider response schema contains recursive $ref: {ref}"
                )
            ref_target = resolve_ref(ref)
            normalized_ref = normalize(ref_target, ref_stack | {ref})
            if not isinstance(normalized_ref, dict):
                raise RuntimeError(
                    f"Provider response $ref does not target an object: {ref}"
                )
            normalized.update(normalized_ref)
            for key, value in node.items():
                if key != "$ref":
                    normalized[key] = normalize(value, ref_stack)
        else:
            for key, value in node.items():
                if key not in {"$defs", "$ref"}:
                    normalized[key] = normalize(value, ref_stack)

        if normalized.get("type") == "object":
            normalized.setdefault("additionalProperties", False)
            properties = normalized.get("properties")
            if isinstance(properties, dict):
                normalized["properties"] = normalize(properties)
                original_required = node.get("required")
                required_names = (
                    set(original_required)
                    if isinstance(original_required, list)
                    else set()
                )
                normalized_properties = normalized["properties"]
                for property_name, property_schema in normalized_properties.items():
                    if (
                        not isinstance(property_schema, dict)
                        or (
                            isinstance(original_required, list)
                            and property_name not in required_names
                        )
                        or (
                            isinstance(property_schema, dict)
                            and "default" in property_schema
                        )
                    ):
                        if isinstance(property_schema, dict):
                            normalized_properties[property_name] = make_nullable(
                                property_schema
                            )
                normalized["required"] = list(normalized_properties)

        return normalized

    normalized = normalize(result)
    if not isinstance(normalized, dict):
        raise RuntimeError("Provider response schema must be a JSON object")
    normalized.pop("$defs", None)
    return normalized


@dataclass(frozen=True)
class ImageInput:
    """The image input type."""
    data: bytes
    mime_type: str = "image/png"


class TextProvider(Protocol):
    """The text provider type."""
    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
        max_tokens: int = 32768,
    ) -> str:
        """Generate text from a prompt and optional image inputs.

        Args:
            model: Provider-specific model identifier.
            prompt: Text prompt sent to the provider.
            images: Optional image inputs for vision-capable models.
            temperature: Sampling temperature.
            response_schema: Optional JSON response schema.
            max_tokens: Maximum output tokens requested from the provider.

        Returns:
            The provider-generated text response.
        """
        ...


class GeminiProvider:
    """The gemini provider type."""
    def __init__(self, api_key: str, max_output_tokens: int | None = None):
        """Handle init.

        Args:
            api_key (str): Description of api key.
        """
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self.max_output_tokens = max_output_tokens

    def effective_max_output_tokens(self, model: str, requested: int) -> int:
        return _effective_max_output_tokens(
            provider="gemini",
            model=model,
            requested=requested,
            configured_limit=self.max_output_tokens,
        )

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
        max_tokens: int = 32768,
    ) -> str:
        """Execute generate text.

        Args:
            model (str): Description of model.
            prompt (str): Description of prompt.
            images (Iterable[ImageInput]): Description of images.
            temperature (float): Description of temperature.
            response_schema (dict | None): Description of response schema.

        Returns:
            str: The operation result.

        Raises:
            RuntimeError: If the operation cannot be completed.
        """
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

        config: dict[str, Any] = {
            "response_mime_type": "application/json",
            "temperature": temperature,
            "max_output_tokens": _effective_max_output_tokens(
                provider="gemini",
                model=model,
                requested=max_tokens,
                configured_limit=self.max_output_tokens,
            ),
        }
        if response_schema is not None:
            config["response_json_schema"] = _strict_json_schema(response_schema)

        response = self._client.models.generate_content(
            model=model,
            contents=cast(Any, contents),
            config=cast(Any, config),
        )
        candidates = getattr(response, "candidates", None)
        if isinstance(candidates, list):
            for candidate in candidates:
                finish_reason = getattr(candidate, "finish_reason", None)
                reason_name = getattr(finish_reason, "name", None)
                reason_value = (
                    reason_name if isinstance(reason_name, str) else str(finish_reason)
                )
                if reason_value.strip().upper().rstrip("]").split(".")[-1] == "MAX_TOKENS":
                    raise OutputTruncated(
                        "Gemini provider stopped because max_tokens was reached"
                    )
        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Provider returned no text")
        return text


class OpenAICompatibleProvider:
    """The open a i compatible provider type."""
    def __init__(
        self,
        api_key: str,
        base_url: str | None = None,
        *,
        provider: str = "openai",
        max_output_tokens: int | None = None,
    ):
        """Handle init.

        Args:
            api_key (str): Description of api key.
            base_url (str | None): Description of base url.

        Raises:
            RuntimeError: If the operation cannot be completed.
        """
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI-compatible providers require the 'openai' package"
            ) from exc

        self.provider = provider
        self.max_output_tokens = max_output_tokens
        if base_url:
            self._client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self._client = OpenAI(api_key=api_key)

    def effective_max_output_tokens(self, model: str, requested: int) -> int:
        return _effective_max_output_tokens(
            provider=self.provider,
            model=model,
            requested=requested,
            configured_limit=self.max_output_tokens,
        )

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
        max_tokens: int = 32768,
    ) -> str:
        """Execute generate text.

        Args:
            model (str): Description of model.
            prompt (str): Description of prompt.
            images (Iterable[ImageInput]): Description of images.
            temperature (float): Description of temperature.
            response_schema (dict | None): Description of response schema.

        Returns:
            str: The operation result.

        Raises:
            RuntimeError: If the operation cannot be completed.
        """
        content: list[dict] = [{"type": "text", "text": prompt}]
        for image in images:
            encoded = base64.b64encode(image.data).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{image.mime_type};base64,{encoded}"},
                }
            )

        if response_schema is None:
            response_format: dict[str, Any] = {"type": "json_object"}
        elif self.provider == "openai":
            response_format = {
                "type": "json_schema",
                "json_schema": {
                    "name": "provider_response",
                    "strict": True,
                    "schema": _strict_json_schema(response_schema),
                },
            }
        else:
            response_format = {"type": "json_object"}

        effective_max_tokens = _effective_max_output_tokens(
            provider=self.provider,
            model=model,
            requested=max_tokens,
            configured_limit=self.max_output_tokens,
        )
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": cast(Any, [{"role": "user", "content": content}]),
            "temperature": temperature,
            "response_format": cast(Any, response_format),
            "timeout": 300,
        }
        if _uses_max_completion_tokens(self.provider, model):
            request_kwargs["max_completion_tokens"] = effective_max_tokens
        else:
            request_kwargs["max_tokens"] = effective_max_tokens
        response = self._client.chat.completions.create(**request_kwargs)
        if not response.choices:
            raise RuntimeError("Provider returned no choices")
        choice = response.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason == "length":
            raise OutputTruncated(
                "OpenAI-compatible provider stopped because max_tokens was reached"
            )
        text = choice.message.content
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("Provider returned no text")
        return text


class AnthropicProvider:
    """The anthropic provider type."""
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.anthropic.com",
        *,
        max_output_tokens: int | None = None,
    ):
        """Handle init.

        Args:
            api_key (str): Description of api key.
            base_url (str): Description of base url.
        """
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_output_tokens = max_output_tokens

    def effective_max_output_tokens(self, model: str, requested: int) -> int:
        return _effective_max_output_tokens(
            provider="anthropic",
            model=model,
            requested=requested,
            configured_limit=self.max_output_tokens,
        )

    def generate_text(
        self,
        *,
        model: str,
        prompt: str,
        images: Iterable[ImageInput] = (),
        temperature: float = 0.2,
        response_schema: dict | None = None,
        max_tokens: int = 32768,
    ) -> str:
        """Execute generate text.

        Args:
            model (str): Description of model.
            prompt (str): Description of prompt.
            images (Iterable[ImageInput]): Description of images.
            temperature (float): Description of temperature.
            response_schema (dict | None): Description of response schema.

        Returns:
            str: The operation result.

        Raises:
            RuntimeError: If the operation cannot be completed.
        """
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

        effective_max_tokens = _effective_max_output_tokens(
            provider="anthropic",
            model=model,
            requested=max_tokens,
            configured_limit=self.max_output_tokens,
        )
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": effective_max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": content}],
            "stream": True,
        }
        if response_schema is not None:
            payload["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": _strict_json_schema(response_schema),
                }
            }

        text_parts: list[str] = []
        stop_reason: str | None = None
        event_name: str | None = None
        data_lines: list[str] = []

        def process_sse_event() -> None:
            nonlocal stop_reason
            if not data_lines:
                return
            data = "\n".join(data_lines).strip()
            if not data or data == "[DONE]":
                return
            try:
                event_data = json.loads(data)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Anthropic provider returned invalid streaming data: {exc}"
                ) from exc
            if not isinstance(event_data, dict):
                raise RuntimeError(
                    "Anthropic provider returned invalid streaming event"
                )

            event_type = event_data.get("type")
            if event_name == "error" or event_type == "error":
                error = event_data.get("error")
                if isinstance(error, dict):
                    message = error.get("message") or error.get("type")
                else:
                    message = str(error) if error else None
                raise RuntimeError(
                    f"Anthropic provider error{': ' + str(message) if message else ''}"
                )
            if event_type == "content_block_delta":
                delta = event_data.get("delta")
                if isinstance(delta, dict) and delta.get("type") == "text_delta":
                    text = delta.get("text")
                    if isinstance(text, str):
                        text_parts.append(text)
            if event_type == "message_delta":
                delta = event_data.get("delta")
                if isinstance(delta, dict):
                    candidate = delta.get("stop_reason")
                    if isinstance(candidate, str):
                        stop_reason = candidate

        with httpx.stream(
            "POST",
            f"{self.base_url}/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json=payload,
            timeout=300,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    process_sse_event()
                    event_name = None
                    data_lines = []
                    continue
                if line.startswith(":"):
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())

            process_sse_event()

        if stop_reason == "max_tokens":
            raise OutputTruncated(
                "Anthropic provider stopped because max_tokens was reached"
            )
        text = "".join(text_parts)
        if not text.strip():
            raise RuntimeError("Provider returned no text")
        return text


def _first_env(*names: str) -> str | None:
    """Handle first env.

    Args:
        names (str): Description of names.

    Returns:
        str | None: The operation result.
    """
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
    max_output_tokens: int | None = None,
) -> TextProvider:
    """Execute create text provider.

    Args:
        provider (str): Description of provider.
        api_key (str | None): Description of api key.
        base_url (str | None): Description of base url.

    Returns:
        TextProvider: The operation result.

    Raises:
        RuntimeError: If the operation cannot be completed.
    """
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
        "deepseek": ("DEEPSEEK_API_KEY",),
        "kimi": ("KIMI_API_KEY", "MOONSHOT_API_KEY"),
    }
    key = api_key or _first_env(*(env_names.get(provider, ("OPENAI_API_KEY",))))
    if not key:
        names = " or ".join(env_names.get(provider, ("OPENAI_API_KEY",)))
        raise RuntimeError(f"Set {names} before running synthesis.")

    if provider == "gemini":
        if max_output_tokens is None:
            return GeminiProvider(key)
        return GeminiProvider(key, max_output_tokens=max_output_tokens)
    if provider == "anthropic":
        return AnthropicProvider(
            key,
            base_url or "https://api.anthropic.com",
            max_output_tokens=max_output_tokens,
        )
    if provider == "deepseek":
        return OpenAICompatibleProvider(
            key,
            base_url or "https://api.deepseek.com",
            provider="deepseek",
            max_output_tokens=max_output_tokens,
        )
    if provider == "kimi":
        return OpenAICompatibleProvider(
            key,
            base_url or "https://api.moonshot.cn/v1",
            provider="kimi",
            max_output_tokens=max_output_tokens,
        )
    if provider in {"openai", "openai_compatible"}:
        return OpenAICompatibleProvider(
            key,
            base_url,
            provider="openai" if provider == "openai" else "openai_compatible",
            max_output_tokens=max_output_tokens,
        )

    raise RuntimeError(
        f"Unsupported AI provider '{provider}'. "
        "Use gemini, openai, anthropic, deepseek, kimi, or openai_compatible."
    )

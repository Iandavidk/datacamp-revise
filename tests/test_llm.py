"""Test llm functionality."""
import json
import unittest
import tempfile
from pathlib import Path
from unittest import mock

from datacamp_revise.models import (
    ChapterBundle,
    ChapterRevision,
    CodeExample,
    Flashcard,
)
from datacamp_revise.synthesize.llm import (
    EmptySource,
    OutputTruncated,
    _build_chapter_prompt,
    _require_response_text,
    _retry_synthesis,
    chapter_bundle_has_source_content,
    synthesize_chapter,
    synthesize_course,
)
from datacamp_revise.synthesize.providers import (
    _strict_json_schema,
    create_text_provider,
)


class ResponseTextTests(unittest.TestCase):
    """The response text tests type."""
    def test_returns_response_text(self):
        """Execute test returns response text.
        """
        class Response:
            """The response type."""
            text = '{"chapter_number": 1}'

        self.assertEqual(
            _require_response_text(Response(), "Chapter"),
            '{"chapter_number": 1}',
        )

    def test_rejects_missing_text(self):
        """Execute test rejects missing text.
        """
        class Response:
            """The response type."""
            text = None

        with self.assertRaisesRegex(RuntimeError, "Chapter synthesis returned no text"):
            _require_response_text(Response(), "Chapter")

    def test_rejects_blank_text(self):
        """Execute test rejects blank text.
        """
        class Response:
            """The response type."""
            text = "   "

        with self.assertRaisesRegex(RuntimeError, "Course synthesis returned no text"):
            _require_response_text(Response(), "Course")

    def test_accepts_plain_text(self):
        """Execute test accepts plain text.
        """
        self.assertEqual(
            _require_response_text('{"chapter_number": 1}', "Chapter"),
            '{"chapter_number": 1}',
        )

    def test_extracts_json_from_markdown_fence(self):
        """Execute test extracts fenced JSON.
        """
        self.assertEqual(
            _require_response_text(
                '```json\n{"chapter_number": 1}\n```',
                "Chapter",
            ),
            '{"chapter_number": 1}',
        )


class ChapterPromptTests(unittest.TestCase):
    """The chapter prompt tests type."""
    def test_null_provider_values_map_to_model_defaults(self):
        code_example = CodeExample.model_validate({
            "title": "Example",
            "explanation": "Explanation",
            "code": "print('hello')",
            "source_ref": None,
        })
        flashcard = Flashcard.model_validate({
            "front": "Question",
            "back": "Answer",
            "tags": None,
        })
        revision = ChapterRevision.model_validate({
            "chapter_number": 1,
            "chapter_title": "Basics",
            "study_guide_markdown": None,
            "mental_model_summary": "Summary",
            "key_concepts": ["Concept"],
            "common_pitfalls": ["Pitfall"],
            "code_examples": [code_example.model_dump()],
            "active_recall_qa": [],
            "flashcards": [flashcard.model_dump()],
        })

        self.assertEqual(revision.study_guide_markdown, "")
        self.assertEqual(revision.code_examples[0].source_ref, "")
        self.assertEqual(revision.flashcards[0].tags, [])

    def test_empty_bundle_is_detected_when_sources_contain_only_blank_text(self):
        bundle = ChapterBundle(
            chapter_number=2,
            chapter_title="Testing",
            slides=[],
            transcripts=[],
        )

        self.assertFalse(chapter_bundle_has_source_content(bundle))

    def test_bundle_with_source_text_is_detected(self):
        from datacamp_revise.models import SlidePage

        bundle = ChapterBundle(
            chapter_number=2,
            chapter_title="Testing",
            slides=[SlidePage(page_number=1, text="Use a function.")],
        )

        self.assertTrue(chapter_bundle_has_source_content(bundle))

    def test_synthesis_refuses_empty_bundle_before_provider_call(self):
        class Provider:
            def generate_text(self, **kwargs):
                raise AssertionError("provider should not be called")

        bundle = ChapterBundle(
            chapter_number=2,
            chapter_title="Testing",
        )

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "no slide or transcript source text"):
                synthesize_chapter(
                    client=Provider(),
                    model="test-model",
                    course_title="Test Course",
                    course_code=123,
                    bundle=bundle,
                    cache_path=Path(tmp) / "chapter.json",
                )

    def test_prompts_for_complete_long_form_integrated_study_guide(self):
        """Execute test prompts for complete long form integrated study guide.
        """
        bundle = ChapterBundle(
            chapter_number=2,
            chapter_title="Testing",
        )

        prompt = _build_chapter_prompt("Test Course", 123, bundle)

        self.assertIn("9,000-12,000 words", prompt)
        self.assertIn("slide deck and video transcripts", prompt)
        self.assertIn("study_guide_markdown", prompt)
        self.assertIn("Do not invent", prompt)

    def test_prompt_scales_word_target_to_deepseek_output_limit(self):
        class DeepSeekProvider:
            def effective_max_output_tokens(self, model, requested):
                return 8192

        bundle = ChapterBundle(
            chapter_number=2,
            chapter_title="Testing",
        )

        prompt = _build_chapter_prompt(
            "Test Course",
            123,
            bundle,
            max_output_tokens=32768,
            client=DeepSeekProvider(),
            model="deepseek-chat",
        )

        self.assertIn("3,378-4,505 words", prompt)
        self.assertNotIn("8,000-12,000 words", prompt)

    def test_prompt_keeps_large_output_target_capped_at_12k_words(self):
        bundle = ChapterBundle(
            chapter_number=2,
            chapter_title="Testing",
        )

        prompt = _build_chapter_prompt(
            "Test Course",
            123,
            bundle,
            max_output_tokens=32768,
        )

        self.assertIn("9,000-12,000 words", prompt)


class CourseSynthesisTests(unittest.TestCase):
    """Tests for the reduce-step response contract."""

    def test_reduce_schema_excludes_chapters_and_keeps_them_local(self):
        chapter = ChapterRevision(
            chapter_number=1,
            chapter_title="Basics",
            study_guide_markdown="Full chapter guide",
            mental_model_summary="Central model",
            key_concepts=["Concept"],
            common_pitfalls=["Pitfall"],
            code_examples=[],
            active_recall_qa=[],
            flashcards=[],
        )

        class Provider:
            def __init__(self):
                self.kwargs = None

            def generate_text(self, **kwargs):
                self.kwargs = kwargs
                return '{"executive_summary":"Summary","cheatsheet_markdown":"Cheatsheet"}'

        provider = Provider()
        with tempfile.TemporaryDirectory() as tmp:
            result = synthesize_course(
                client=provider,
                model="reduce-model",
                course_title="Test Course",
                course_code=123,
                chapters=[chapter],
                cache_path=Path(tmp) / "course.json",
            )

        provider_kwargs = provider.kwargs
        if provider_kwargs is None:
            self.fail("generate_text was not called")

        schema = provider_kwargs["response_schema"]
        self.assertNotIn("chapters", schema["properties"])
        self.assertNotIn("chapter_number", json.dumps(schema))
        self.assertEqual(provider_kwargs["max_tokens"], 32768)
        self.assertEqual(result.chapters, [chapter])
        self.assertEqual(result.executive_summary, "Summary")
        self.assertEqual(result.cheatsheet_markdown, "Cheatsheet")


class ProviderFactoryTests(unittest.TestCase):
    """The provider factory tests type."""
    def test_aliases_claude_to_anthropic(self):
        """Execute test aliases claude to anthropic.
        """
        provider = create_text_provider("claude", api_key="test-key")
        self.assertEqual(provider.__class__.__name__, "AnthropicProvider")

    def test_aliases_google_to_gemini(self):
        """Execute test aliases google to gemini.
        """
        with mock.patch(
            "datacamp_revise.synthesize.providers.GeminiProvider"
        ) as gemini_provider:
            create_text_provider("google", api_key="test-key")
            gemini_provider.assert_called_once_with("test-key")

    def test_openai_compatible_requires_api_key(self):
        """Execute test openai compatible requires api key.
        """
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                create_text_provider("openai")

    def test_deepseek_does_not_fall_back_to_openai_key(self):
        """DeepSeek requires its own API key instead of reusing OpenAI credentials."""
        with mock.patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "openai-secret"},
            clear=True,
        ):
            with self.assertRaisesRegex(RuntimeError, "DEEPSEEK_API_KEY"):
                create_text_provider("deepseek")

    def test_kimi_does_not_fall_back_to_openai_key(self):
        """Kimi requires a Kimi or Moonshot key instead of reusing OpenAI credentials."""
        with mock.patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "openai-secret"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "KIMI_API_KEY or MOONSHOT_API_KEY",
            ):
                create_text_provider("kimi")

    def test_openai_uses_strict_json_schema(self):
        """OpenAI-compatible providers send a strict JSON schema when supplied."""
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content='{"answer":"ok"}'))
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider(
                "openai",
                api_key="test-key",
                base_url="https://example.test/v1",
            )

        text = provider.generate_text(
            model="openai-test",
            prompt="Answer",
            response_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
            },
        )

        self.assertEqual(text, '{"answer":"ok"}')
        call = client.chat.completions.create.call_args.kwargs
        response_format = call["response_format"]
        self.assertEqual(response_format["type"], "json_schema")
        self.assertTrue(response_format["json_schema"]["strict"])
        self.assertFalse(
            response_format["json_schema"]["schema"]["additionalProperties"]
        )

    def test_deepseek_uses_json_object_format_with_schema(self):
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content='{"answer":"ok"}'))
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider("deepseek", api_key="test-key")

        provider.generate_text(
            model="deepseek-chat",
            prompt="Answer",
            response_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
            },
        )

        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["response_format"], {"type": "json_object"})

    def test_kimi_uses_json_object_format_with_schema(self):
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content='{"answer":"ok"}'))
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider("kimi", api_key="test-key")

        provider.generate_text(
            model="kimi-test",
            prompt="Answer",
            response_schema={
                "type": "object",
                "properties": {"answer": {"type": "string"}},
            },
        )

        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["response_format"], {"type": "json_object"})

    def test_gpt4o_mini_uses_completion_limit_and_parameter(self):
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content='{"answer":"ok"}'))
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider("openai", api_key="test-key")

        provider.generate_text(
            model="gpt-4o-mini",
            prompt="Answer",
            max_tokens=32768,
        )

        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["max_completion_tokens"], 16384)
        self.assertNotIn("max_tokens", call)

    def test_openai_compatible_does_not_apply_openai_model_heuristics(self):
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content='{"answer":"ok"}'))
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider(
                "openai_compatible",
                api_key="test-key",
                base_url="https://example.test/v1",
            )

        provider.generate_text(
            model="gpt-4o-mini",
            prompt="Answer",
            max_tokens=32768,
        )

        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["max_tokens"], 32768)
        self.assertNotIn("max_completion_tokens", call)
        self.assertEqual(call["response_format"], {"type": "json_object"})

    def test_deepseek_uses_8k_limit_and_max_tokens(self):
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content='{"answer":"ok"}'))
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider("deepseek", api_key="test-key")

        provider.generate_text(
            model="deepseek-chat",
            prompt="Answer",
            max_tokens=32768,
        )

        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["max_tokens"], 8192)
        self.assertNotIn("max_completion_tokens", call)

    def test_configured_output_limit_applies_to_openai(self):
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(message=mock.Mock(content='{"answer":"ok"}'))
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider(
                "openai",
                api_key="test-key",
                max_output_tokens=4096,
            )

        provider.generate_text(
            model="gpt-4.1",
            prompt="Answer",
            max_tokens=32768,
        )

        call = client.chat.completions.create.call_args.kwargs
        self.assertEqual(call["max_completion_tokens"], 4096)

    def test_400_errors_are_not_retried(self):
        class BadRequestError(Exception):
            status_code = 400

        self.assertFalse(_retry_synthesis(BadRequestError("bad request")))

    def test_other_http_4xx_errors_are_not_retried(self):
        class HttpError(Exception):
            status_code = 404

        self.assertFalse(_retry_synthesis(HttpError("not found")))

    def test_transient_http_4xx_errors_are_retried(self):
        for status_code in (408, 409, 429):
            with self.subTest(status_code=status_code):
                class HttpError(Exception):
                    pass

                error = HttpError("transient request failure")
                error.status_code = status_code
                self.assertTrue(_retry_synthesis(error))

    def test_server_errors_are_retried(self):
        for status_code in (500, 529):
            with self.subTest(status_code=status_code):
                class HttpError(Exception):
                    pass

                error = HttpError("server failure")
                error.status_code = status_code
                self.assertTrue(_retry_synthesis(error))

    def test_transient_status_from_response_is_retried(self):
        class Response:
            status_code = 429

        class HttpError(Exception):
            response = Response()

        self.assertTrue(_retry_synthesis(HttpError("rate limited")))

    def test_output_truncation_errors_are_not_retried(self):
        truncation_errors = (
            OutputTruncated("Gemini provider stopped because max_tokens was reached"),
            OutputTruncated(
                "OpenAI-compatible provider stopped because max_tokens was reached"
            ),
        )

        for error in truncation_errors:
            with self.subTest(error=str(error)):
                self.assertFalse(_retry_synthesis(error))

    def test_empty_source_errors_are_not_retried(self):
        self.assertFalse(_retry_synthesis(EmptySource("No source text")))

    def test_gemini_uses_provider_safe_json_schema(self):
        """Gemini uses response_json_schema and inlines Pydantic refs."""
        client = mock.Mock()
        client.models.generate_content.return_value.text = '{"answer":"ok"}'

        with mock.patch("google.genai.Client", return_value=client):
            provider = create_text_provider("gemini", api_key="test-key")

        schema = {
            "$defs": {
                "Nested": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                },
            },
            "type": "object",
            "properties": {"nested": {"$ref": "#/$defs/Nested"}},
        }

        text = provider.generate_text(
            model="gemini-test",
            prompt="Answer",
            response_schema=schema,
        )

        self.assertEqual(text, '{"answer":"ok"}')
        config = client.models.generate_content.call_args.kwargs["config"]
        self.assertIn("response_json_schema", config)
        self.assertNotIn("response_schema", config)
        strict = config["response_json_schema"]
        self.assertNotIn("$defs", strict)
        self.assertNotIn("$ref", json.dumps(strict))
        self.assertFalse(strict["additionalProperties"])
        self.assertFalse(strict["properties"]["nested"]["additionalProperties"])

    def test_gemini_detects_max_tokens_finish_reason(self):
        client = mock.Mock()
        candidate = mock.Mock()
        candidate.finish_reason = "MAX_TOKENS"
        response = mock.Mock(text='{"answer":', candidates=[candidate])
        client.models.generate_content.return_value = response

        with mock.patch("google.genai.Client", return_value=client):
            provider = create_text_provider("gemini", api_key="test-key")

        with self.assertRaisesRegex(
            RuntimeError,
            "Gemini provider stopped because max_tokens was reached",
        ):
            provider.generate_text(model="gemini-test", prompt="Answer")

    def test_openai_detects_length_finish_reason(self):
        client = mock.Mock()
        client.chat.completions.create.return_value.choices = [
            mock.Mock(
                finish_reason="length",
                message=mock.Mock(content='{"answer":'),
            )
        ]

        with mock.patch("openai.OpenAI", return_value=client):
            provider = create_text_provider("openai", api_key="test-key")

        with self.assertRaisesRegex(
            RuntimeError,
            "OpenAI-compatible provider stopped because max_tokens was reached",
        ):
            provider.generate_text(model="openai-test", prompt="Answer")

    def test_anthropic_requests_large_structured_output(self):
        """Anthropic requests enough tokens and sends the JSON schema."""
        provider = create_text_provider("anthropic", api_key="test-key")
        schema = {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "nested": {
                    "$ref": "#/$defs/Nested",
                },
            },
            "$defs": {
                "Nested": {
                    "type": "object",
                    "properties": {"value": {"type": "integer"}},
                    "required": ["value"],
                },
            },
        }

        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.iter_lines.return_value = [
            "event: message_start",
            'data: {"type":"message_start","message":{"stop_reason":null}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"{\\"answer\\""}}',
            "",
            "event: content_block_delta",
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":":\\"ok\\"}"}}',
            "",
            "event: message_delta",
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}',
            "",
        ]

        stream_context = mock.MagicMock()
        stream_context.__enter__.return_value = response
        with mock.patch(
            "httpx.stream",
            return_value=stream_context,
        ) as stream_mock:
            text = provider.generate_text(
                model="claude-test",
                prompt="Answer",
                response_schema=schema,
            )

        self.assertEqual(text, '{"answer":"ok"}')
        stream_context.__enter__.assert_called_once_with()
        payload = stream_mock.call_args.kwargs["json"]
        self.assertEqual(payload["max_tokens"], 32768)
        self.assertTrue(payload["stream"])
        self.assertEqual(stream_mock.call_args.kwargs["timeout"], 300)
        self.assertEqual(
            payload["output_config"]["format"]["schema"],
            {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "nested": {
                        "type": "object",
                        "properties": {"value": {"type": "integer"}},
                        "required": ["value"],
                        "additionalProperties": False,
                    },
                },
                "required": ["answer", "nested"],
                "additionalProperties": False,
            },
        )

    def test_anthropic_stream_detects_max_tokens_stop(self):
        """Anthropic streaming reports a max_tokens stop instead of returning partial text."""
        provider = create_text_provider("anthropic", api_key="test-key")
        response = mock.MagicMock()
        response.raise_for_status.return_value = None
        response.iter_lines.return_value = [
            "event: content_block_delta",
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"partial"}}',
            "",
            "event: message_delta",
            'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"}}',
            "",
        ]
        stream_context = mock.MagicMock()
        stream_context.__enter__.return_value = response

        with mock.patch("httpx.stream", return_value=stream_context):
            with self.assertRaisesRegex(
                RuntimeError,
                "stopped because max_tokens was reached",
            ):
                provider.generate_text(model="claude-test", prompt="Answer")

    def test_strict_schema_inlines_refs_and_closes_objects(self):
        schema = {
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                },
            },
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {"$ref": "#/$defs/Item"},
                },
            },
        }

        strict = _strict_json_schema(schema)
        chapter_strict = _strict_json_schema(
            ChapterRevision.model_json_schema()
        )

        self.assertNotIn("$defs", strict)
        self.assertNotIn("$ref", json.dumps(strict))
        self.assertFalse(strict["additionalProperties"])
        self.assertFalse(
            strict["properties"]["items"]["items"]["additionalProperties"]
        )
        self.assertEqual(
            set(chapter_strict["required"]),
            set(chapter_strict["properties"]),
        )
        chapter_properties = chapter_strict["properties"]
        self.assertIn("null", json.dumps(chapter_properties["study_guide_markdown"]))
        self.assertIn("null", json.dumps(chapter_properties["code_examples"]["items"]["properties"]["source_ref"]))
        self.assertIn("null", json.dumps(chapter_properties["flashcards"]["items"]["properties"]["tags"]))
        self.assertNotIn("$defs", json.dumps(chapter_strict))
        self.assertNotIn("$ref", json.dumps(chapter_strict))
        self.assertFalse(chapter_strict["additionalProperties"])


if __name__ == "__main__":
    unittest.main()

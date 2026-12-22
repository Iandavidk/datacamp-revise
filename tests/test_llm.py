"""Test llm functionality."""
import json
import unittest
import tempfile
from pathlib import Path
from unittest import mock

from datacamp_revise.models import ChapterBundle, ChapterRevision
from datacamp_revise.synthesize.llm import (
    _build_chapter_prompt,
    _require_response_text,
    synthesize_course,
)
from datacamp_revise.synthesize.providers import create_text_provider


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
    def test_prompts_for_complete_long_form_integrated_study_guide(self):
        """Execute test prompts for complete long form integrated study guide.
        """
        bundle = ChapterBundle(
            chapter_number=2,
            chapter_title="Testing",
        )

        prompt = _build_chapter_prompt("Test Course", 123, bundle)

        self.assertIn("20-30 printed pages", prompt)
        self.assertIn("8,000-12,000 words", prompt)
        self.assertIn("slide deck and video transcripts", prompt)
        self.assertIn("study_guide_markdown", prompt)
        self.assertIn("Do not invent", prompt)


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

        schema = provider.kwargs["response_schema"]
        self.assertNotIn("chapters", schema["properties"])
        self.assertNotIn("chapter_number", json.dumps(schema))
        self.assertEqual(provider.kwargs["max_tokens"], 32768)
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

    def test_anthropic_requests_large_structured_output(self):
        """Anthropic requests enough tokens and sends the JSON schema."""
        provider = create_text_provider("anthropic", api_key="test-key")
        schema = {"type": "object", "properties": {"answer": {"type": "string"}}}

        response = mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": '{"answer":"ok"}'}],
        }

        with mock.patch(
            "httpx.post",
            return_value=response,
        ) as post_mock:
            text = provider.generate_text(
                model="claude-test",
                prompt="Answer",
                response_schema=schema,
            )

        self.assertEqual(text, '{"answer":"ok"}')
        payload = post_mock.call_args.kwargs["json"]
        self.assertEqual(payload["max_tokens"], 32768)
        self.assertEqual(post_mock.call_args.kwargs["timeout"], 300)
        self.assertEqual(
            payload["output_config"]["format"]["schema"],
            schema,
        )


if __name__ == "__main__":
    unittest.main()

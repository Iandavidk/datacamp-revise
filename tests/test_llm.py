"""Test llm functionality."""
import unittest
from unittest import mock

from datacamp_revise.models import ChapterBundle
from datacamp_revise.synthesize.llm import _build_chapter_prompt, _require_response_text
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


if __name__ == "__main__":
    unittest.main()

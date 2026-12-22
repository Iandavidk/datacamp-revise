import unittest
from unittest import mock

from datacamp_revise.models import ChapterBundle
from datacamp_revise.synthesize.llm import _build_chapter_prompt, _require_response_text
from datacamp_revise.synthesize.providers import create_text_provider


class ResponseTextTests(unittest.TestCase):
    def test_returns_response_text(self):
        class Response:
            text = '{"chapter_number": 1}'

        self.assertEqual(
            _require_response_text(Response(), "Chapter"),
            '{"chapter_number": 1}',
        )

    def test_rejects_missing_text(self):
        class Response:
            text = None

        with self.assertRaisesRegex(RuntimeError, "Chapter synthesis returned no text"):
            _require_response_text(Response(), "Chapter")

    def test_rejects_blank_text(self):
        class Response:
            text = "   "

        with self.assertRaisesRegex(RuntimeError, "Course synthesis returned no text"):
            _require_response_text(Response(), "Course")

    def test_accepts_plain_text(self):
        self.assertEqual(
            _require_response_text('{"chapter_number": 1}', "Chapter"),
            '{"chapter_number": 1}',
        )


class ChapterPromptTests(unittest.TestCase):
    def test_prompts_for_complete_long_form_integrated_study_guide(self):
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
    def test_aliases_claude_to_anthropic(self):
        provider = create_text_provider("claude", api_key="test-key")
        self.assertEqual(provider.__class__.__name__, "AnthropicProvider")

    def test_aliases_google_to_gemini(self):
        with mock.patch(
            "datacamp_revise.synthesize.providers.GeminiProvider"
        ) as gemini_provider:
            create_text_provider("google", api_key="test-key")
            gemini_provider.assert_called_once_with("test-key")

    def test_openai_compatible_requires_api_key(self):
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                create_text_provider("openai")


if __name__ == "__main__":
    unittest.main()

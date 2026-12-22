import unittest

from datacamp_revise.synthesize.llm import _require_response_text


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


if __name__ == "__main__":
    unittest.main()

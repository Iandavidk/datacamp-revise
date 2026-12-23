"""Test ingest functionality."""
import unittest

from datacamp_revise.ingest.catalog import extract_course_code, normalize_course_url
from datacamp_revise.ingest.outline import (
    exercise_index_from_url,
    infer_exercise_type,
    normalize_datacamp_url,
)
from datacamp_revise.ingest.transcripts import (
    _extract_payload_segments,
    is_login_redirect,
    should_skip_http_status,
)


class IngestUrlTests(unittest.TestCase):
    """The ingest url tests type."""
    def test_normalizes_and_filters_catalog_course_urls(self):
        self.assertEqual(
            normalize_course_url("/courses/intermediate-dax-in-power-bi"),
            "https://www.datacamp.com/courses/intermediate-dax-in-power-bi",
        )
        self.assertEqual(
            normalize_course_url("https://www.datacamp.com/campus/courses/example"),
            "",
        )
        self.assertEqual(
            normalize_course_url("https://www.datacamp.com/courses-all?page=2"),
            "",
        )

    def test_extracts_course_code_from_structured_data_or_svg_markup(self):
        html = (
            '<script type="application/ld+json">'
            '{"@type":"Course","identifier":"course-29092"}'
            "</script>"
        )
        self.assertEqual(extract_course_code(html), 29092)
        self.assertEqual(
            extract_course_code(
                '<svg><mask id="course-36306-traditional-statement-frame-mask-0"></mask></svg>'
            ),
            36306,
        )

    def test_normalizes_app_course_url_to_www(self):
        """Execute test normalizes app course url to www.
        """
        url = (
            "https://app.datacamp.com/campus/courses/"
            "developing-python-packages/from-loose-code-to-local-package?ex=1"
        )

        self.assertEqual(
            normalize_datacamp_url(url),
            "https://www.datacamp.com/campus/courses/"
            "developing-python-packages/from-loose-code-to-local-package?ex=1",
        )

    def test_normalization_preserves_unrelated_datacamp_url(self):
        """Execute test normalization preserves unrelated datacamp url.
        """
        url = "https://www.datacamp.com/courses/developing-python-packages"
        self.assertEqual(normalize_datacamp_url(url), url)

    def test_normalization_replaces_app_subdomain(self):
        """Execute test normalization replaces app subdomain.
        """
        url = "https://app.datacamp.com/campus/courses/course-name/video?ex=7"
        normalized = normalize_datacamp_url(url)
        self.assertIn("www.datacamp.com", normalized)
        self.assertNotIn("app.datacamp.com", normalized)

    def test_extracts_exercise_index(self):
        """Execute test extracts exercise index.
        """
        url = "https://app.datacamp.com/campus/courses/course-name/video?ex=42"
        self.assertEqual(exercise_index_from_url(url), 42)
        self.assertIsNone(
            exercise_index_from_url("https://www.datacamp.com/courses/course-name")
        )
        self.assertIsNone(
            exercise_index_from_url("https://www.datacamp.com/course?ex=invalid")
        )

    def test_infers_video_exercises_from_outline_metadata(self):
        self.assertEqual(
            infer_exercise_type({"exerciseType": "video", "text": "Introduction"}),
            "video",
        )
        self.assertEqual(
            infer_exercise_type(
                {"text": "Video exercise", "href": "https://www.datacamp.com/course?ex=1"}
            ),
            "video",
        )
        self.assertEqual(
            infer_exercise_type(
                {"href": "https://www.datacamp.com/campus/courses/course/video?ex=7"}
            ),
            "video",
        )

    def test_infers_coding_and_quiz_exercises_as_non_video(self):
        coding_row = {"exerciseType": "coding", "text": "Write a function"}
        quiz_row = {"exerciseType": "multiple-choice", "text": "Check your understanding"}
        unknown_row = {"text": "Exercise", "href": "https://www.datacamp.com/course?ex=3"}

        self.assertEqual(infer_exercise_type(coding_row), "coding")
        self.assertEqual(infer_exercise_type(quiz_row), "non-video")
        self.assertEqual(infer_exercise_type(unknown_row), "non-video")

    def test_does_not_infer_video_from_course_slug_or_unrelated_title(self):
        self.assertEqual(
            infer_exercise_type(
                {
                    "text": "Introduction",
                    "href": (
                        "https://www.datacamp.com/campus/courses/"
                        "video-processing-in-python/introduction?ex=1"
                    ),
                }
            ),
            "non-video",
        )
        self.assertEqual(
            infer_exercise_type(
                {
                    "text": "Video game sales",
                    "href": "https://www.datacamp.com/campus/courses/data-analysis?ex=2",
                }
            ),
            "non-video",
        )

    def test_detects_login_redirects(self):
        """Execute test detects login redirects.
        """
        self.assertTrue(is_login_redirect("https://app.datacamp.com/login"))
        self.assertTrue(is_login_redirect("https://www.datacamp.com/users/sign-in"))
        self.assertFalse(
            is_login_redirect(
                "https://www.datacamp.com/campus/courses/"
                "developing-python-packages?ex=1"
            )
        )

    def test_skips_http_errors(self):
        """Execute test skips http errors.
        """
        self.assertTrue(should_skip_http_status(403))
        self.assertTrue(should_skip_http_status(404))
        self.assertFalse(should_skip_http_status(200))
        self.assertFalse(should_skip_http_status(None))

    def test_extracts_only_speech_text_from_payload(self):
        payload = [
            {
                "startTime": 65,
                "text": "  This is the transcript. ",
                "speakerId": "speaker-123",
            },
            {"caption": "A second caption"},
        ]

        segments = _extract_payload_segments(payload)

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].timestamp, "1:05")
        self.assertEqual(segments[0].text, "This is the transcript.")
        self.assertEqual(segments[1].text, "A second caption")

    def test_payload_extraction_ignores_ids_and_short_values(self):
        payload = {
            "id": "speaker-123",
            "cues": [
                {"text": "x", "start": 12},
                {"text": "Useful spoken content", "start": 13},
            ],
        }

        segments = _extract_payload_segments([payload])

        self.assertEqual([segment.text for segment in segments], ["Useful spoken content"])


if __name__ == "__main__":
    unittest.main()

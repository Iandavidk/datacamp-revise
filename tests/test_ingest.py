"""Test ingest functionality."""
import unittest

from datacamp_revise.ingest.outline import (
    exercise_index_from_url,
    normalize_datacamp_url,
)
from datacamp_revise.ingest.transcripts import (
    is_login_redirect,
    should_skip_http_status,
)


class IngestUrlTests(unittest.TestCase):
    """The ingest url tests type."""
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


if __name__ == "__main__":
    unittest.main()

"""Tests for static HTML discovery and export behavior."""
import json
import tempfile
import unittest
from pathlib import Path

from datacamp_revise.export.html import (
    build_static_site,
    discover_courses,
    render_markdown,
    rewrite_markdown_links,
)


class HtmlExportTests(unittest.TestCase):
    def create_course(
        self,
        output_root: Path,
        slug: str,
        title: str,
        chapter_count: int = 2,
    ) -> Path:
        course_dir = output_root / slug
        chapters_dir = course_dir / "chapters"
        chapters_dir.mkdir(parents=True)
        (course_dir / "COURSE_REVISION.md").write_text(
            f"# {title} - Revision Guide\n\n"
            "## Chapters\n"
            "- [Chapter 1](chapters/chapter_01.md)\n",
            encoding="utf-8",
        )
        for number in range(1, chapter_count + 1):
            (chapters_dir / f"chapter_{number:02d}.md").write_text(
                f"# Chapter {number}: Chapter {number} title\n\n"
                "## Key concepts\n"
                "- A concept\n\n"
                "```python\n"
                "print('hello')\n"
                "```\n",
                encoding="utf-8",
            )
        (course_dir / "notebooks").mkdir()
        (course_dir / "notebooks" / "chapter_01.ipynb").write_text("{}", encoding="utf-8")
        (course_dir / "anki_flashcards.csv").write_text("Front,Back,Tags\n", encoding="utf-8")
        return course_dir

    def test_discovery_requires_revision_and_chapters_and_uses_manifest_titles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_root = root / "output"
            manifests_dir = root / "config"
            manifests_dir.mkdir()
            (manifests_dir / "alpha.yaml").write_text(
                "slug: alpha-course\ntitle: Alpha Course\n",
                encoding="utf-8",
            )
            self.create_course(output_root, "alpha-course", "Alpha Course")
            incomplete_dir = output_root / "incomplete-course"
            incomplete_dir.mkdir(parents=True)
            (incomplete_dir / "COURSE_REVISION.md").write_text("# Incomplete\n", encoding="utf-8")

            courses = discover_courses(output_root, manifests_dir)

            self.assertEqual([course.slug for course in courses], ["alpha-course"])
            self.assertEqual(courses[0].title, "Alpha Course")
            self.assertEqual(courses[0].chapter_count, 2)
            self.assertTrue(courses[0].has_notebooks)
            self.assertTrue(courses[0].has_flashcards)

    def test_build_static_site_writes_home_course_chapters_and_catalog(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_root = root / "output"
            manifests_dir = root / "config"
            manifests_dir.mkdir()
            (manifests_dir / "alpha.yaml").write_text(
                "slug: alpha-course\ntitle: Alpha Course\n",
                encoding="utf-8",
            )
            self.create_course(output_root, "alpha-course", "Alpha Course")

            courses = build_static_site(
                output_root,
                manifests_dir=manifests_dir,
                site_root=root / "site",
            )

            site_root = root / "site"
            self.assertEqual(len(courses), 1)
            home = (site_root / "index.html").read_text(encoding="utf-8")
            course = (site_root / "alpha-course" / "index.html").read_text(encoding="utf-8")
            chapter = (
                site_root / "alpha-course" / "chapters" / "chapter_01.html"
            ).read_text(encoding="utf-8")
            catalog = json.loads((site_root / "catalog.json").read_text(encoding="utf-8"))

            self.assertIn("Available courses", home)
            self.assertIn("Alpha Course", home)
            self.assertIn('href="chapters/chapter_01.html"', course)
            self.assertIn("Chapter 1 title", chapter)
            self.assertIn('href="chapter_02.html"', chapter)
            self.assertTrue((site_root / "assets" / "style.css").is_file())
            self.assertTrue((site_root / "alpha-course" / "notebooks" / "chapter_01.ipynb").is_file())
            self.assertTrue((site_root / "alpha-course" / "anki_flashcards.csv").is_file())
            self.assertEqual(catalog["courses"][0]["chapter_count"], 2)

    def test_markdown_links_and_heading_anchors_are_rendered_safely(self):
        rewritten = rewrite_markdown_links(
            "[Chapter](chapters/chapter_01.md)\n"
            "[External](https://example.com/guide.md)\n"
            "[Section](#overview)"
        )

        self.assertIn("chapters/chapter_01.html", rewritten)
        self.assertIn("https://example.com/guide.md", rewritten)
        self.assertIn("#overview", rewritten)

        html = render_markdown("# Overview\n## Overview\n<script>alert(1)</script>")
        self.assertIn('<h1 id="overview">Overview</h1>', html)
        self.assertIn('<h2 id="overview-2">Overview</h2>', html)
        self.assertNotIn("<script>", html)


if __name__ == "__main__":
    unittest.main()

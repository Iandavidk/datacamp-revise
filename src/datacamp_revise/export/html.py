"""Static HTML site export for generated course revision artifacts."""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape
from markdown_it import MarkdownIt


@dataclass(frozen=True)
class ChapterPage:
    number: int
    title: str
    filename: str


@dataclass(frozen=True)
class CoursePage:
    slug: str
    title: str
    chapter_count: int
    chapter_files: tuple[ChapterPage, ...]
    has_notebooks: bool
    has_flashcards: bool


TEMPLATE_DIR = Path(__file__).with_name("templates")
STATIC_DIR = Path(__file__).with_name("static")


def _markdown_renderer() -> MarkdownIt:
    renderer = MarkdownIt("default", {"html": False})
    renderer.enable("table")
    return renderer


def _slug(value: str) -> str:
    value = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return value or "section"


def _add_heading_ids(html: str) -> str:
    used: set[str] = set()

    def replace(match: re.Match[str]) -> str:
        level = match.group(1)
        text = re.sub(r"<[^>]+>", "", match.group(2))
        base = _slug(text)
        anchor = base
        suffix = 2
        while anchor in used:
            anchor = f"{base}-{suffix}"
            suffix += 1
        used.add(anchor)
        return f'<h{level} id="{anchor}">{match.group(2)}</h{level}>'

    return re.sub(r"<h([1-6])>(.*?)</h\1>", replace, html, flags=re.DOTALL)


def render_markdown(markdown_text: str) -> str:
    """Render Markdown safely and add heading anchors."""
    rendered = _markdown_renderer().render(markdown_text)
    return _add_heading_ids(rendered)


def rewrite_markdown_links(markdown_text: str) -> str:
    """Convert Markdown file links to HTML links."""

    def replace(match: re.Match[str]) -> str:
        prefix, target, suffix = match.group(1), match.group(2), match.group(3)
        if "://" in target or target.startswith("#"):
            return match.group(0)
        path, _, fragment = target.partition("#")
        if path.lower().endswith(".md"):
            path = path[:-3] + ".html"
        if fragment:
            path += "#" + fragment
        return prefix + path + suffix

    return re.sub(r"(\]\()([^)]+)(\))", replace, markdown_text)


def load_manifest_titles(manifests_dir: Path) -> dict[str, str]:
    titles: dict[str, str] = {}
    if not manifests_dir.is_dir():
        return titles
    for manifest_path in sorted(manifests_dir.glob("*.yaml")):
        try:
            data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
        except (OSError, yaml.YAMLError):
            continue
        if isinstance(data, dict) and isinstance(data.get("slug"), str):
            titles[data["slug"]] = str(data.get("title") or data["slug"])
    return titles


def chapter_title(markdown_path: Path) -> tuple[int, str]:
    match = re.match(r"^#\s+(?:Chapter\s+(\d+):\s*)?(.*)$", markdown_path.read_text(encoding="utf-8"), re.MULTILINE)
    if match:
        number = int(match.group(1)) if match.group(1) else _chapter_number(markdown_path)
        title = match.group(2).strip()
        if title:
            return number, title
    return _chapter_number(markdown_path), markdown_path.stem.replace("_", " ").title()


def _chapter_number(markdown_path: Path) -> int:
    match = re.search(r"chapter_(\d+)", markdown_path.stem, re.IGNORECASE)
    return int(match.group(1)) if match else 0


def discover_courses(output_root: Path, manifests_dir: Path | None = None) -> list[CoursePage]:
    titles = load_manifest_titles(manifests_dir) if manifests_dir else {}
    courses: list[CoursePage] = []
    if not output_root.is_dir():
        return courses

    for course_dir in sorted((path for path in output_root.iterdir() if path.is_dir()), key=lambda path: path.name):
        if course_dir.name == "site":
            continue
        revision_path = course_dir / "COURSE_REVISION.md"
        chapters_dir = course_dir / "chapters"
        if not revision_path.is_file() or not chapters_dir.is_dir():
            continue

        chapter_paths = sorted(chapters_dir.glob("chapter_*.md"))
        chapters: list[ChapterPage] = []
        for markdown_path in chapter_paths:
            number, title = chapter_title(markdown_path)
            chapters.append(
                ChapterPage(
                    number=number,
                    title=title,
                    filename=f"{markdown_path.stem}.html",
                )
            )
        if not chapters:
            continue

        courses.append(
            CoursePage(
                slug=course_dir.name,
                title=titles.get(course_dir.name, course_dir.name.replace("-", " ").title()),
                chapter_count=len(chapters),
                chapter_files=tuple(chapters),
                has_notebooks=(course_dir / "notebooks").is_dir(),
                has_flashcards=(course_dir / "anki_flashcards.csv").is_file(),
            )
        )
    return courses


def _create_environment() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(("html", "xml")),
    )


def copy_static_assets(site_root: Path) -> None:
    if not STATIC_DIR.is_dir():
        return
    asset_dir = site_root / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    for source in STATIC_DIR.iterdir():
        if source.is_file():
            shutil.copy2(source, asset_dir / source.name)


def build_course_pages(
    output_root: Path,
    site_root: Path,
    course: CoursePage,
) -> None:
    course_output = output_root / course.slug
    course_site = site_root / course.slug
    chapter_site = course_site / "chapters"
    chapter_site.mkdir(parents=True, exist_ok=True)

    notebooks_output = course_output / "notebooks"
    if course.has_notebooks and notebooks_output.is_dir():
        shutil.copytree(notebooks_output, course_site / "notebooks", dirs_exist_ok=True)
    if course.has_flashcards:
        shutil.copy2(
            course_output / "anki_flashcards.csv",
            course_site / "anki_flashcards.csv",
        )

    environment = _create_environment()
    revision_text = rewrite_markdown_links(
        (course_output / "COURSE_REVISION.md").read_text(encoding="utf-8")
    )
    (course_site / "index.html").write_text(
        environment.get_template("course.html").render(
            course=course,
            revision_html=render_markdown(revision_text),
            assets_prefix="../",
            home_prefix="../index.html",
        ),
        encoding="utf-8",
    )

    for index, chapter in enumerate(course.chapter_files):
        markdown_path = course_output / "chapters" / f"{Path(chapter.filename).stem}.md"
        chapter_markdown = rewrite_markdown_links(markdown_path.read_text(encoding="utf-8"))
        previous_chapter = course.chapter_files[index - 1] if index > 0 else None
        next_chapter = course.chapter_files[index + 1] if index + 1 < len(course.chapter_files) else None
        (chapter_site / chapter.filename).write_text(
            environment.get_template("chapter.html").render(
                course=course,
                chapter=chapter,
                chapter_html=render_markdown(chapter_markdown),
                previous_chapter=previous_chapter,
                next_chapter=next_chapter,
                assets_prefix="../../",
                home_prefix="../../index.html",
            ),
            encoding="utf-8",
        )


def build_static_site(
    output_root: Path,
    manifests_dir: Path | None = None,
    site_root: Path | None = None,
) -> list[CoursePage]:
    """Discover completed courses and build a complete static site."""
    output_root = Path(output_root)
    site_root = Path(site_root) if site_root is not None else output_root / "site"
    manifests_dir = Path(manifests_dir) if manifests_dir is not None else None
    site_root.mkdir(parents=True, exist_ok=True)
    copy_static_assets(site_root)

    courses = discover_courses(output_root, manifests_dir)
    for course in courses:
        build_course_pages(output_root, site_root, course)

    environment = _create_environment()
    (site_root / "index.html").write_text(
        environment.get_template("home.html").render(
            courses=courses,
            assets_prefix="./",
            home_prefix="./index.html",
        ),
        encoding="utf-8",
    )
    (site_root / "catalog.json").write_text(
        json.dumps(
            {
                "courses": [
                    {
                        "slug": course.slug,
                        "title": course.title,
                        "chapter_count": course.chapter_count,
                        "has_notebooks": course.has_notebooks,
                        "has_flashcards": course.has_flashcards,
                    }
                    for course in courses
                ]
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return courses

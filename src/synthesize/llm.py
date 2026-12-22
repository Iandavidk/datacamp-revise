from __future__ import annotations
import json
from pathlib import Path
from google import genai
from tenacity import retry, stop_after_attempt, wait_exponential
from datacamp_revise.models import ChapterBundle, ChapterRevision, CourseRevision


def _format_transcripts(bundle: ChapterBundle) -> str:
    chunks: list[str] = []
    for t in bundle.transcripts:
        chunks.append(f"### Video {t.exercise_index}: {t.title} ({t.url})")
        for s in t.segments:
            chunks.append(f"[{s.timestamp}] {s.heading}: {s.text}".strip())
    return "\n".join(chunks)


def _format_slides_text(bundle: ChapterBundle) -> str:
    parts: list[str] = []
    for sl in bundle.slides:
        marker = " [VISION_FALLBACK]" if sl.needs_vision else ""
        parts.append(f"--- Slide {sl.page_number}{marker} ---\n{sl.text}")
    return "\n\n".join(parts)


def _require_response_text(response: object, revision_type: str) -> str:
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"{revision_type} synthesis returned no text")
    return text


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def synthesize_chapter(
    client: genai.Client,
    model: str,
    course_title: str,
    course_code: int,
    bundle: ChapterBundle,
    cache_path: Path,
    max_vision_slides: int = 8,
) -> ChapterRevision:
    if cache_path.exists():
        return ChapterRevision.model_validate_json(cache_path.read_text(encoding="utf-8"))

    prompt = f"""
You are creating exam-grade revision materials for DataCamp course "{course_title}" (code {course_code}),
Chapter {bundle.chapter_number}: "{bundle.chapter_title}".

Combine the slide deck and video transcripts into structured JSON matching the schema.
Rules:
1. Treat slides as the source of truth for spelling, package names, module paths, and CLI commands.
2. Include runnable, self-contained Python code examples where applicable (mark any environment-specific
   setup clearly so notebooks remain executable).
3. Create concise Anki flashcards and active-recall Q&A pairs.

SLIDES TEXT:
{_format_slides_text(bundle)}

TRANSCRIPTS:
{_format_transcripts(bundle)}
""".strip()

    contents: list = [prompt]
    vision_attached = 0
    for sl in bundle.slides:
        if sl.needs_vision and sl.image_path and vision_attached < max_vision_slides:
            img_bytes = Path(sl.image_path).read_bytes()
            contents.append({"inline_data": {"mime_type": "image/png", "data": img_bytes}})
            vision_attached += 1

    response = client.models.generate_content(
        model=model,
        contents=contents,
        config={
            "response_mime_type": "application/json",
            "response_schema": ChapterRevision,
            "temperature": 0.2,
        },
    )

    revision = ChapterRevision.model_validate_json(
        _require_response_text(response, "Chapter")
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(revision.model_dump_json(indent=2), encoding="utf-8")
    return revision


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=20))
def synthesize_course(
    client: genai.Client,
    model: str,
    course_title: str,
    course_code: int,
    chapters: list[ChapterRevision],
    cache_path: Path,
) -> CourseRevision:
    if cache_path.exists():
        return CourseRevision.model_validate_json(cache_path.read_text(encoding="utf-8"))

    compact_chapters = [
        {
            "chapter_number": c.chapter_number,
            "chapter_title": c.chapter_title,
            "mental_model_summary": c.mental_model_summary,
            "key_concepts": c.key_concepts,
            "common_pitfalls": c.common_pitfalls,
        }
        for c in chapters
    ]

    prompt = f"""
Create a cross-chapter executive summary and cheatsheet_markdown for "{course_title}" (code {course_code}).
Deduplicate repeated intro/recap points and organize commands/APIs into clean Markdown tables.

CHAPTER SUMMARIES:
{json.dumps(compact_chapters, indent=2)}
""".strip()

    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "response_schema": CourseRevision,
            "temperature": 0.2,
        },
    )

    course_rev = CourseRevision.model_validate_json(
        _require_response_text(response, "Course")
    )
    course_rev.chapters = chapters
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(course_rev.model_dump_json(indent=2), encoding="utf-8")
    return course_rev
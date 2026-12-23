"""AI synthesis functions for chapter and course revisions."""
from __future__ import annotations
import json
from pathlib import Path
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential
from datacamp_revise.models import (
    ChapterBundle,
    ChapterRevision,
    CourseRevision,
    CourseSummary,
)
from datacamp_revise.synthesize.providers import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    ImageInput,
    OutputTruncated,
    TextProvider,
)


class EmptySource(RuntimeError):
    """Raised when synthesis has no usable source text."""


def chapter_bundle_has_source_content(bundle: ChapterBundle) -> bool:
    """Return whether a chapter bundle contains usable slide or transcript text."""
    if any(slide.text.strip() for slide in bundle.slides if slide.text):
        return True
    return any(
        segment.text.strip()
        for transcript in bundle.transcripts
        for segment in transcript.segments
        if segment.text
    )


def _format_transcripts(bundle: ChapterBundle) -> str:
    """Handle format transcripts.

    Args:
        bundle (ChapterBundle): Description of bundle.

    Returns:
        str: The operation result.
    """
    chunks: list[str] = []
    for t in bundle.transcripts:
        chunks.append(f"### Video {t.exercise_index}: {t.title} ({t.url})")
        for s in t.segments:
            chunks.append(f"[{s.timestamp}] {s.heading}: {s.text}".strip())
    return "\n".join(chunks)


def _format_slides_text(bundle: ChapterBundle) -> str:
    """Handle format slides text.

    Args:
        bundle (ChapterBundle): Description of bundle.

    Returns:
        str: The operation result.
    """
    parts: list[str] = []
    for sl in bundle.slides:
        marker = " [VISION_FALLBACK]" if sl.needs_vision else ""
        parts.append(f"--- Slide {sl.page_number}{marker} ---\n{sl.text}")
    return "\n\n".join(parts)


def _require_response_text(response: object, revision_type: str) -> str:
    """Handle require response text.

    Args:
        response (object): Description of response.
        revision_type (str): Description of revision type.

    Returns:
        str: The operation result.

    Raises:
        RuntimeError: If the operation cannot be completed.
    """
    text = response if isinstance(response, str) else getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError(f"{revision_type} synthesis returned no text")
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    if text.startswith("{") or text.startswith("["):
        return text
    object_start = text.find("{")
    array_start = text.find("[")
    starts = [position for position in (object_start, array_start) if position >= 0]
    if not starts:
        raise RuntimeError(f"{revision_type} synthesis returned invalid JSON text")
    start = min(starts)
    end = text.rfind("}" if text[start] == "{" else "]")
    if end <= start:
        raise RuntimeError(f"{revision_type} synthesis returned invalid JSON text")
    return text[start : end + 1]


def _retry_synthesis(exc: BaseException) -> bool:
    """Retry transient/provider failures, but not permanent request failures."""
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        response = getattr(exc, "response", None)
        status_code = getattr(response, "status_code", None)
    if (
        isinstance(status_code, int)
        and status_code not in (408, 409, 429)
        and 400 <= status_code < 500
    ):
        return False
    if isinstance(exc, (OutputTruncated, EmptySource)):
        return False
    return True


def _build_chapter_prompt(
    course_title: str,
    course_code: int,
    bundle: ChapterBundle,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    client: TextProvider | None = None,
    model: str | None = None,
) -> str:
    """Handle build chapter prompt.

    Args:
        course_title (str): Description of course title.
        course_code (int): Description of course code.
        bundle (ChapterBundle): Description of bundle.

    Returns:
        str: The operation result.
    """
    effective_output_tokens = max_output_tokens
    if client is not None and model is not None:
        resolver = getattr(client, "effective_max_output_tokens", None)
        if callable(resolver):
            effective_output_tokens = resolver(model, max_output_tokens)

    # Leave room in the JSON response for required fields and escaping.  A
    # conservative cap of 12,000 words preserves the existing target for
    # providers with large output windows.
    word_budget = min(12000, max(1000, int(effective_output_tokens * 0.55)))
    word_minimum = max(750, int(word_budget * 0.75))

    return f"""
You are creating a complete, exam-grade study guide for DataCamp course "{course_title}"
(code {course_code}), Chapter {bundle.chapter_number}: "{bundle.chapter_title}".

Use BOTH the slide deck and video transcripts. Integrate their explanations into one
coherent chapter targeting approximately {word_minimum:,}-{word_budget:,} words.
Do not produce a short revision summary. Build the guide from the supplied material so
a student can study this chapter comprehensively without needing to rewatch the videos
or open the slides.

Required structure for study_guide_markdown:
1. Chapter learning objectives and a short chapter roadmap.
2. A detailed explanation of every major concept, concept-by-concept.
3. Clear definitions, notation, terminology, and intuitive explanations.
4. How the concepts relate to one another and a chapter mental model.
5. Step-by-step walkthroughs and worked examples from or grounded in the sources.
6. Runnable, self-contained Python/code examples where applicable.
7. Tables, comparisons, decision rules, and "when to use" guidance.
8. Common mistakes, misconceptions, edge cases, and troubleshooting.
9. A chapter recap, active-recall questions, and a final exam/self-study checklist.

Source and evidence rules:
- Treat slide text as the source of truth for spelling, package names, module paths,
  CLI commands, formulas, and exact examples.
- Use transcripts for additional explanations, motivation, and step-by-step narration.
- Cite sources inline using slide page numbers and video exercise/timestamps, for example
  "[Slide 7]" or "[Video 3 at 02:15]".
- Do not invent facts, datasets, APIs, commands, or examples not supported by the supplied
  sources. Clearly label any useful generalization or practice exercise as "Instructor-added".
- Prefer depth and specificity over repetition. If the supplied material is short, cover
  it thoroughly; do not pad with unrelated material.

Continue filling the structured fields as well:
- mental_model_summary: concise synthesis of the chapter's central mental model.
- key_concepts: the important concepts to remember.
- common_pitfalls: frequent mistakes and misconceptions.
- code_examples: runnable examples grounded in the sources.
- active_recall_qa: substantial question/answer pairs for spaced practice.
- flashcards: concise Anki cards.

SLIDES TEXT:
{_format_slides_text(bundle)}

TRANSCRIPTS:
{_format_transcripts(bundle)}
""".strip()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception(_retry_synthesis),
    reraise=True,
)
def synthesize_chapter(
    client: TextProvider,
    model: str,
    course_title: str,
    course_code: int,
    bundle: ChapterBundle,
    cache_path: Path,
    max_vision_slides: int = 8,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> ChapterRevision:
    """Execute synthesize chapter.

    Args:
        client (TextProvider): Description of client.
        model (str): Description of model.
        course_title (str): Description of course title.
        course_code (int): Description of course code.
        bundle (ChapterBundle): Description of bundle.
        cache_path (Path): Description of cache path.
        max_vision_slides (int): Description of max vision slides.

    Returns:
        ChapterRevision: The operation result.

    Raises:
        RuntimeError: If the bundle contains no usable source text.
    """
    if not chapter_bundle_has_source_content(bundle):
        raise EmptySource(
            f"Chapter {bundle.chapter_number} has no slide or transcript source text"
        )

    if cache_path.exists():
        return ChapterRevision.model_validate_json(cache_path.read_text(encoding="utf-8"))

    prompt = _build_chapter_prompt(
        course_title,
        course_code,
        bundle,
        max_output_tokens=max_output_tokens,
        client=client,
        model=model,
    )

    contents: list[ImageInput] = []
    vision_attached = 0
    for sl in bundle.slides:
        if sl.needs_vision and sl.image_path and vision_attached < max_vision_slides:
            img_bytes = Path(sl.image_path).read_bytes()
            contents.append(ImageInput(img_bytes))
            vision_attached += 1

    response_text = client.generate_text(
        model=model,
        prompt=prompt
        + "\n\nReturn only valid JSON matching this JSON Schema:\n"
        + json.dumps(ChapterRevision.model_json_schema()),
        images=contents,
        temperature=0.2,
        response_schema=ChapterRevision.model_json_schema(),
        max_tokens=max_output_tokens,
    )

    revision = ChapterRevision.model_validate_json(
        _require_response_text(response_text, "Chapter")
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(revision.model_dump_json(indent=2), encoding="utf-8")
    return revision


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=20),
    retry=retry_if_exception(_retry_synthesis),
    reraise=True,
)
def synthesize_course(
    client: TextProvider,
    model: str,
    course_title: str,
    course_code: int,
    chapters: list[ChapterRevision],
    cache_path: Path,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> CourseRevision:
    """Execute synthesize course.

    Args:
        client (TextProvider): Description of client.
        model (str): Description of model.
        course_title (str): Description of course title.
        course_code (int): Description of course code.
        chapters (list[ChapterRevision]): Description of chapters.
        cache_path (Path): Description of cache path.

    Returns:
        CourseRevision: The operation result.
    """
    if cache_path.exists():
        return CourseRevision.model_validate_json(cache_path.read_text(encoding="utf-8"))

    compact_chapters = [
        {"chapter_number": c.chapter_number, "chapter_title": c.chapter_title,
         "mental_model_summary": c.mental_model_summary, "key_concepts": c.key_concepts,
         "common_pitfalls": c.common_pitfalls}
        for c in chapters
    ]

    prompt = f"""
Create a cross-chapter executive summary and cheatsheet_markdown for "{course_title}" (code {course_code}).
Deduplicate repeated intro/recap points and organize commands/APIs into clean Markdown tables.

CHAPTER SUMMARIES:
{json.dumps(compact_chapters, indent=2)}
""".strip()

    response_text = client.generate_text(
        model=model,
        prompt=prompt
        + "\n\nReturn only valid JSON matching this JSON Schema:\n"
        + json.dumps(CourseSummary.model_json_schema()),
        temperature=0.2,
        response_schema=CourseSummary.model_json_schema(),
        max_tokens=max_output_tokens,
    )

    course_summary = CourseSummary.model_validate_json(
        _require_response_text(response_text, "Course")
    )
    course_rev = CourseRevision(
        course_title=course_title,
        course_code=course_code,
        executive_summary=course_summary.executive_summary,
        cheatsheet_markdown=course_summary.cheatsheet_markdown,
        chapters=chapters,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(course_rev.model_dump_json(indent=2), encoding="utf-8")
    return course_rev

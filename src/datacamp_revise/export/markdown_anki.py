"""Markdown revision-guide and Anki CSV export utilities."""
from __future__ import annotations
import csv
from pathlib import Path
from datacamp_revise.models import CourseRevision


def write_markdown_and_anki(course: CourseRevision, out_dir: Path) -> None:
    """Execute write markdown and anki.

    Args:
        course (CourseRevision): Description of course.
        out_dir (Path): Description of out dir.

    Returns:
        None: The operation result.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    chapters_dir = out_dir / "chapters"
    chapters_dir.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        f"# {course.course_title} — Revision Guide",
        "",
        "## Executive Summary",
        course.executive_summary,
        "",
        "## Master Cheatsheet",
        course.cheatsheet_markdown,
        "",
        "## Chapters",
    ]

    anki_rows: list[list[str]] = []

    for ch in course.chapters:
        ch_lines = [f"# Chapter {ch.chapter_number}: {ch.chapter_title}", ""]
        if ch.study_guide_markdown.strip():
            ch_lines.append(ch.study_guide_markdown.strip())
        else:
            ch_lines.extend(
                [
                    "## Mental Model",
                    ch.mental_model_summary,
                    "",
                    "## Key Concepts",
                    *[f"- {k}" for k in ch.key_concepts],
                    "",
                    "## Common Pitfalls",
                    *[f"- {p}" for p in ch.common_pitfalls],
                    "",
                    "## Code & Commands",
                ]
            )
            for ex in ch.code_examples:
                ch_lines.extend(
                    [
                        f"### {ex.title} ({ex.source_ref})",
                        ex.explanation,
                        "```python",
                        ex.code,
                        "```",
                    ]
                )
        ch_lines.extend(["", "## Structured Active Recall"])
        for qa in ch.active_recall_qa:
            ch_lines.append(f"- **Q:** {qa.q}\n  - **A:** {qa.a}")

        ch_md = "\n".join(ch_lines)
        (chapters_dir / f"chapter_{ch.chapter_number:02d}.md").write_text(ch_md, encoding="utf-8")

        lines.append(f"- [Chapter {ch.chapter_number}: {ch.chapter_title}](chapters/chapter_{ch.chapter_number:02d}.md)")

        for card in ch.flashcards:
            tags = " ".join([f"dc::{course.course_code}", f"ch{ch.chapter_number}", *card.tags])
            anki_rows.append([card.front, card.back, tags])

    (out_dir / "COURSE_REVISION.md").write_text("\n".join(lines), encoding="utf-8")

    with (out_dir / "anki_flashcards.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Front", "Back", "Tags"])
        writer.writerows(anki_rows)

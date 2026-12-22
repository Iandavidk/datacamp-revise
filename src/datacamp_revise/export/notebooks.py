"""Jupyter notebook generation for course chapters."""
from __future__ import annotations
import re
from pathlib import Path
import nbformat as nbf
from datacamp_revise.models import ChapterRevision, CourseRevision


def _slug(s: str) -> str:
    """Handle slug.

    Args:
        s (str): Description of s.

    Returns:
        str: The operation result.
    """
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:48]


def build_chapter_notebook(course: CourseRevision, ch: ChapterRevision, out_path: Path) -> Path:
    """Execute build chapter notebook.

    Args:
        course (CourseRevision): Description of course.
        ch (ChapterRevision): Description of ch.
        out_path (Path): Description of out path.

    Returns:
        Path: The operation result.
    """
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }

    cells = [
        nbf.v4.new_markdown_cell(
            f"# {course.course_title}\n"
            f"## Chapter {ch.chapter_number}: {ch.chapter_title}\n\n"
            f"{ch.mental_model_summary}"
        ),
        nbf.v4.new_markdown_cell(
            "### Key Concepts\n" + "\n".join(f"- {k}" for k in ch.key_concepts)
        ),
        nbf.v4.new_markdown_cell(
            "### Common Pitfalls\n" + "\n".join(f"- {p}" for p in ch.common_pitfalls)
        ),
    ]

    for idx, ex in enumerate(ch.code_examples, start=1):
        cells.append(
            nbf.v4.new_markdown_cell(
                f"### Example {idx}: {ex.title}\n"
                f"{ex.explanation}\n\n"
                f"*Source:* `{ex.source_ref or 'slides/transcript'}`"
            )
        )
        cells.append(nbf.v4.new_code_cell(ex.code))

    qa_md = ["### Self-Check Questions (Expand mentally before reading answers)"]
    for i, qa in enumerate(ch.active_recall_qa, start=1):
        qa_md.append(f"{i}. **Q:** {qa.q}\n   - **A:** {qa.a}")
    cells.append(nbf.v4.new_markdown_cell("\n".join(qa_md)))

    nb["cells"] = cells
    nbf.validate(nb)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        nbf.write(nb, f)
    return out_path


def generate_course_notebooks(course: CourseRevision, notebooks_dir: Path) -> list[Path]:
    """Execute generate course notebooks.

    Args:
        course (CourseRevision): Description of course.
        notebooks_dir (Path): Description of notebooks dir.

    Returns:
        list[Path]: The operation result.
    """
    paths: list[Path] = []
    for ch in course.chapters:
        filename = f"chapter_{ch.chapter_number:02d}_{_slug(ch.chapter_title)}.ipynb"
        paths.append(build_chapter_notebook(course, ch, notebooks_dir / filename))
    return paths

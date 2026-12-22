"""Chapter slide PDF download and page parsing utilities."""
from __future__ import annotations
from pathlib import Path
import httpx
import pypdfium2 as pdfium
from pypdf import PdfReader
from datacamp_revise.models import CourseManifest, SlidePage


def download_and_parse_chapter_slides(
    manifest: CourseManifest,
    chapter_number: int,
    pdf_out_path: Path,
    images_dir: Path,
    min_text_chars: int = 40,
    render_dpi: int = 150,
) -> tuple[Path | None, list[SlidePage]]:
    """Execute download and parse chapter slides.

    Args:
        manifest (CourseManifest): Description of manifest.
        chapter_number (int): Description of chapter number.
        pdf_out_path (Path): Description of pdf out path.
        images_dir (Path): Description of images dir.
        min_text_chars (int): Description of min text chars.
        render_dpi (int): Description of render dpi.

    Returns:
        tuple[Path | None, list[SlidePage]]: The operation result.
    """
    url = manifest.slide_pdf_template.format(
        course_code=manifest.course_code,
        chapter=chapter_number,
    )

    if not pdf_out_path.exists():
        with httpx.Client(timeout=30.0, follow_redirects=True) as client:
            resp = client.get(url)
            if resp.status_code in (403, 404):
                return None, []
            resp.raise_for_status()
            pdf_out_path.parent.mkdir(parents=True, exist_ok=True)
            pdf_out_path.write_bytes(resp.content)

    reader = PdfReader(str(pdf_out_path))
    pdfium_doc = pdfium.PdfDocument(str(pdf_out_path))
    pages: list[SlidePage] = []

    images_dir.mkdir(parents=True, exist_ok=True)
    scale = render_dpi / 72.0

    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        needs_vision = len(text) < min_text_chars
        img_path_str: str | None = None

        if needs_vision:
            bitmap = pdfium_doc[idx - 1].render(scale=scale)
            pil_image = bitmap.to_pil()
            img_path = images_dir / f"chapter_{chapter_number:02d}_slide_{idx:02d}.png"
            pil_image.save(img_path)
            img_path_str = str(img_path)

        pages.append(
            SlidePage(
                page_number=idx,
                text=text,
                image_path=img_path_str,
                needs_vision=needs_vision,
            )
        )

    return pdf_out_path, pages
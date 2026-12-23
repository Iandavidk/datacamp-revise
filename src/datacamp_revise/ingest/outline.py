"""Course outline discovery and DataCamp URL utilities."""
from __future__ import annotations
import re
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit
from playwright.sync_api import sync_playwright
from datacamp_revise.ingest.catalog import switch_to_classic_format
from datacamp_revise.models import CourseManifest, ExerciseItem


def slugify(text: str) -> str:
    """Execute slugify.

    Args:
        text (str): Description of text.

    Returns:
        str: The operation result.
    """
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def normalize_datacamp_url(url: str) -> str:
    """Execute normalize datacamp url.

    Args:
        url (str): Description of url.

    Returns:
        str: The operation result.
    """
    parsed = urlsplit(url)
    hostname = parsed.hostname or ""
    if hostname == "app.datacamp.com" or (
        hostname.endswith(".datacamp.com") and hostname.startswith("app.")
    ):
        parsed = parsed._replace(netloc="www.datacamp.com")
    return urlunsplit(parsed)


def exercise_index_from_url(url: str) -> int | None:
    """Execute exercise index from url.

    Args:
        url (str): Description of url.

    Returns:
        int | None: The operation result.
    """
    ex_values = parse_qs(urlsplit(url).query).get("ex", [])
    if not ex_values:
        return None
    try:
        return int(ex_values[0])
    except ValueError:
        return None


def infer_exercise_type(row: dict) -> str:
    """Infer an exercise type from outline metadata and URL hints."""
    metadata_keys = (
        "exerciseType",
        "exercise_type",
        "type",
        "kind",
        "icon",
        "className",
        "dataType",
    )
    metadata = " ".join(
        str(row[key]).lower()
        for key in metadata_keys
        if row.get(key)
    )

    # Explicit exercise metadata is the most reliable signal.
    if re.search(r"(?:coding|code[_ -]?exercise)", metadata):
        return "coding"
    if re.search(
        r"(?:multiple[_ -]?choice|quiz|tab[_ -]?exercise"
        r"|drag[_ -]?and[_ -]?drop|fill[_ -]?in[_ -]?the[_ -]?blank)",
        metadata,
    ):
        return "non-video"
    if re.search(r"(^|[^a-z])video([^a-z]|$)", metadata):
        return "video"

    # Titles and accessible labels are only used for explicit exercise
    # descriptions. A word such as "video" in an unrelated title is not enough.
    text = " ".join(
        str(row[key]).lower()
        for key in ("text", "ariaLabel")
        if row.get(key)
    )
    if re.search(r"(?:\bcoding\b|\bcode[_ -]?exercise\b)", text):
        return "coding"
    if re.search(
        r"(?:multiple[_ -]?choice|\bquiz\b|\btab[_ -]?exercise\b"
        r"|\bdrag[_ -]?and[_ -]?drop\b|\bfill[_ -]?in[_ -]?the[_ -]?blank\b)",
        text,
    ):
        return "non-video"
    if re.search(r"\bvideo[_ -]?(?:exercise|lesson)\b", text):
        return "video"

    # Match an actual video path segment, not arbitrary words in the course slug.
    href = str(row.get("href") or "").strip()
    if href:
        path = urlsplit(href).path.lower()
        if any(
            re.fullmatch(r"video(?:[_-]?exercise)?", segment)
            for segment in path.split("/")
        ):
            return "video"

    return "non-video"


def fetch_course_outline(
    manifest: CourseManifest,
    storage_state: str | None = None,
    headless: bool = True,
) -> list[ExerciseItem]:
    """Execute fetch course outline.

    Args:
        manifest (CourseManifest): Description of manifest.
        storage_state (str | None): Description of storage state.
        headless (bool): Description of headless.

    Returns:
        list[ExerciseItem]: The operation result.

    Raises:
        RuntimeError: If the operation cannot be completed.
    """
    items: list[ExerciseItem] = []
    public_course_url = normalize_datacamp_url(manifest.course_url)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context()
        page = context.new_page()
        response = page.goto(public_course_url, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(2_000)
        if response is not None and response.status >= 400:
            raise RuntimeError(
                f"DataCamp course navigation returned HTTP {response.status}: {public_course_url}"
            )

        switch_to_classic_format(page)
        page.wait_for_timeout(500)

        raw_exercises = page.evaluate("""() => {
                const results = [];
                const headings = Array.from(document.querySelectorAll('h1, h2, h3, h4, h5, h6'));
                for (const anchor of document.querySelectorAll('a[href]')) {
                    let url;
                    try {
                        url = new URL(anchor.href, location.href);
                    } catch (_) {
                        continue;
                    }
                    if (!url.searchParams.has('ex')) continue;
                    if (!url.pathname.includes('/campus/courses/')) continue;

                    const isBeforeAnchor = (heading) =>
                        heading.compareDocumentPosition(anchor) & Node.DOCUMENT_POSITION_FOLLOWING;
                    const precedingH2 = headings
                        .filter((heading) => heading.tagName === 'H2')
                        .filter(isBeforeAnchor);
                    const precedingH3 = headings
                        .filter((heading) => heading.tagName === 'H3')
                        .filter(isBeforeAnchor);
                    const chapterHeading = precedingH2.at(-1) || precedingH3.at(-1);
                    results.push({
                        href: url.href,
                        ex: url.searchParams.get('ex'),
                        text: (anchor.innerText || anchor.getAttribute('aria-label') || '').trim(),
                        ariaLabel: anchor.getAttribute('aria-label') || '',
                        className: anchor.className || '',
                        exerciseType:
                            anchor.dataset.exerciseType ||
                            anchor.dataset.type ||
                            anchor.closest('[data-exercise-type]')?.dataset.exerciseType ||
                            anchor.closest('[data-testid]')?.dataset.testid ||
                            '',
                        chapterTitle: (chapterHeading?.innerText || '').trim(),
                        chapterSlug: url.pathname.split('/').filter(Boolean).at(-1) || ''
                    });
                }
                return results;
            }""")
        browser.close()

    chapter_numbers: dict[str, int] = {}
    seen_exercises: set[tuple[str, int]] = set()
    for row in raw_exercises:
        exercise_index = exercise_index_from_url(row["href"])
        if exercise_index is None:
            continue
        chapter_slug = row.get("chapterSlug") or ""
        exercise_key = (chapter_slug, exercise_index)
        if exercise_key in seen_exercises:
            continue
        seen_exercises.add(exercise_key)

        chapter_title = row.get("chapterTitle") or chapter_slug.replace("-", " ").title()
        if not chapter_title or chapter_title == "Course outline":
            chapter_title = chapter_slug.replace("-", " ").title()
        if chapter_slug not in chapter_numbers:
            chapter_numbers[chapter_slug] = len(chapter_numbers) + 1
        ch_num = chapter_numbers[chapter_slug]

        title = re.sub(r"\b\d+\s*XP\b", "", row.get("text") or f"Exercise {exercise_index}").strip()
        full_url = normalize_datacamp_url(urljoin(public_course_url, row["href"]))
        exercise_type = infer_exercise_type(row)
        items.append(
            ExerciseItem(
                chapter_number=ch_num,
                chapter_title=chapter_title,
                chapter_slug=slugify(chapter_title),
                exercise_index=exercise_index,
                title=title,
                exercise_type=exercise_type,
                is_video=exercise_type == "video",
                url=full_url,
            )
        )

    return items

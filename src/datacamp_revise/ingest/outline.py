"""Course outline discovery and DataCamp URL utilities."""
from __future__ import annotations
import re
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit
from playwright.sync_api import sync_playwright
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
        items.append(
            ExerciseItem(
                chapter_number=ch_num,
                chapter_title=chapter_title,
                chapter_slug=slugify(chapter_title),
                exercise_index=exercise_index,
                title=title,
                is_video=True,
                url=full_url,
            )
        )

    return items

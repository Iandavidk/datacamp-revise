"""Discover DataCamp course manifests using Playwright."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.parse import parse_qs, urljoin, urlsplit, urlunsplit

import yaml
from playwright.sync_api import Page, sync_playwright

from datacamp_revise.models import CourseManifest


CATALOG_URL = "https://www.datacamp.com/courses-all"
COURSE_PATH_RE = re.compile(r"^/courses/([^/?#]+)$")
CLASSIC_FORMAT_RE = re.compile(r"classic(?:\s*format)?", re.I)
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def create_browser_context(browser):
    """Create a browser context that avoids bot-challenge defaults."""
    return browser.new_context(
        user_agent=BROWSER_USER_AGENT,
        viewport={"width": 1440, "height": 900},
        locale="en-US",
        timezone_id="America/New_York",
    )


def normalize_course_url(url: str) -> str:
    """Return a canonical English public DataCamp course URL."""
    parsed = urlsplit(urljoin("https://www.datacamp.com", url))
    path = parsed.path.rstrip("/")
    match = COURSE_PATH_RE.match(path)
    if not match:
        return ""
    return urlunsplit(("https", "www.datacamp.com", f"/courses/{match.group(1)}", "", ""))


def extract_course_code(html: str) -> int | None:
    """Extract a DataCamp course ID from structured data or SVG DOM markup."""
    for script_match in re.finditer(
        r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        flags=re.I | re.S,
    ):
        try:
            payload = json.loads(script_match.group(1))
        except json.JSONDecodeError:
            continue

        code = _find_course_code_in_object(payload)
        if code is not None:
            return code

    for pattern in (
        r"course-(\d+)-",
        r"course[/_-]?id[^0-9]{0,20}(\d{2,8})",
        r'"(?:course_?id|course_?code|courseId|courseCode|identifier)"\s*:\s*["\']?(\d{2,8})',
        r"https?://[^\"'\s]*?/courses?/(\d+)",
    ):
        match = re.search(pattern, html, flags=re.I)
        if match:
            return int(match.group(1))
    return None


def _find_course_code_in_object(value: object) -> int | None:
    if isinstance(value, dict):
        for key in ("courseId", "course_id", "courseCode", "course_code", "identifier"):
            candidate = value.get(key)
            if isinstance(candidate, (str, int)):
                match = re.search(r"\b(\d{2,8})\b", str(candidate))
                if match:
                    return int(match.group(1))
        for nested in value.values():
            code = _find_course_code_in_object(nested)
            if code is not None:
                return code
    elif isinstance(value, list):
        for nested in value:
            code = _find_course_code_in_object(nested)
            if code is not None:
                return code
    return None


def switch_to_classic_format(page: Page) -> bool:
    """Switch a course page from AI Tutor to Classic Format when available."""
    candidates = (
        page.get_by_role("button", name=CLASSIC_FORMAT_RE),
        page.get_by_role("link", name=CLASSIC_FORMAT_RE),
        page.get_by_text("Classic Format", exact=False),
    )
    for candidate in candidates:
        if candidate.count() == 0:
            continue
        first = candidate.first
        if first.is_visible():
            first.click()
            page.wait_for_timeout(1_000)
            page.wait_for_load_state("domcontentloaded")
            return True
    return False


def discover_course_urls(
    starting_url: str = CATALOG_URL,
    headless: bool = True,
) -> list[str]:
    """Crawl the DataCamp course catalog and return unique course URLs."""
    course_urls: list[str] = []
    seen_urls: set[str] = set()
    seen_pages: set[str] = set()

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        page_number = 1

        while True:
            parsed = urlsplit(starting_url)
            query = parse_qs(parsed.query)
            query["page"] = [str(page_number)]
            from urllib.parse import urlencode

            page_url = urlunsplit(
                (parsed.scheme, parsed.netloc, parsed.path, urlencode(query, doseq=True), "")
            )

            response = None
            found = None
            for attempt in range(3):
                context = create_browser_context(browser)
                page = context.new_page()
                response = page.goto(
                    page_url,
                    wait_until="domcontentloaded",
                    timeout=60_000,
                )
                page.wait_for_timeout(3_000)

                status = response.status if response is not None else None
                if status is not None and status >= 400:
                    context.close()
                    if attempt < 2:
                        continue
                    raise RuntimeError(
                        f"DataCamp catalog navigation returned HTTP {status}: {page_url}"
                    )

                if "Just a moment" in page.title() or "Performing security verification" in page.locator("body").inner_text():
                    context.close()
                    if attempt < 2:
                        continue
                    raise RuntimeError(
                        f"DataCamp returned a bot challenge for the catalog: {page_url}"
                    )

                found = page.evaluate(
                    """() => Array.from(document.querySelectorAll('a[href]'), a => a.href)"""
                )
                context.close()
                break

            if found is None:
                raise RuntimeError(
                    f"DataCamp catalog page could not be loaded: {page_url}"
                )
            page_course_urls: list[str] = []
            for href in found:
                course_url = normalize_course_url(href)
                if course_url and course_url not in seen_urls:
                    seen_urls.add(course_url)
                    page_course_urls.append(course_url)

            if not page_course_urls:
                break

            page_signature = "\n".join(sorted(page_course_urls))
            if page_signature in seen_pages:
                break
            seen_pages.add(page_signature)
            course_urls.extend(page_course_urls)
            page_number += 1

        browser.close()
    return course_urls


def extract_course_manifest(
    course_url: str,
    headless: bool = True,
) -> CourseManifest:
    """Visit one course, switch to Classic Format, and extract its manifest fields."""
    canonical_url = normalize_course_url(course_url)
    if not canonical_url:
        raise RuntimeError(f"Invalid DataCamp course URL: {course_url}")
    slug = urlsplit(canonical_url).path.rstrip("/").rsplit("/", 1)[-1]

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = create_browser_context(browser)
        page = context.new_page()
        response = page.goto(canonical_url, wait_until="domcontentloaded", timeout=60_000)
        if response is not None and response.status >= 400:
            browser.close()
            raise RuntimeError(
                f"DataCamp course navigation returned HTTP {response.status}: {canonical_url}"
            )
        page.wait_for_timeout(3_000)

        switch_to_classic_format(page)
        page.wait_for_timeout(500)

        metadata = page.evaluate(
            """(courseSlug) => {
                const h1 = document.querySelector('h1');
                const ogTitle = document.querySelector('meta[property="og:title"]');
                let title = (h1?.innerText || ogTitle?.getAttribute('content') || '').trim();
                if (title) title = title.replace(/\\s*[-|]\\s*DataCamp\\s*$/i, '').trim();

                const chapterUrls = new Set();
                for (const anchor of document.querySelectorAll('a[href]')) {
                    let url;
                    try { url = new URL(anchor.href, location.href); } catch (_) { continue; }
                    const match = url.pathname.match(
                        new RegExp('/campus/courses/' + courseSlug + '/([^/?#]+)$')
                    );
                    if (match) chapterUrls.add(match[1]);
                }

                const chapterHeadingCount = document.querySelectorAll(
                    'h2[id*="chapter"], h3[id*="chapter"], [data-testid*="chapter"]'
                ).length;

                return {
                    title,
                    html: document.documentElement.outerHTML,
                    chapterCount: chapterUrls.size || chapterHeadingCount
                };
            }""",
            slug,
        )
        browser.close()

    course_code = extract_course_code(metadata["html"])
    if course_code is None:
        raise RuntimeError(f"Could not locate course code for {canonical_url}")

    title = metadata["title"] or slug.replace("-", " ").title()
    max_chapters = int(metadata["chapterCount"] or 12)
    return CourseManifest(
        slug=slug,
        title=title,
        course_code=course_code,
        course_url=canonical_url,
        campus_base_url=f"https://www.datacamp.com/campus/courses/{slug}",
        slide_pdf_template=(
            "https://projector-video-pdf-converter.datacamp.com/"
            "{course_code}/chapter{chapter}.pdf"
        ),
        max_chapters=max_chapters,
        language="en",
    )


def discover_datacamp_courses(
    manifests_dir: Path,
    starting_url: str = CATALOG_URL,
    headless: bool = True,
) -> list[CourseManifest]:
    """Generate one YAML manifest per course found in the catalog."""
    manifests_dir = Path(manifests_dir)
    manifests_dir.mkdir(parents=True, exist_ok=True)

    manifests: list[CourseManifest] = []
    for course_url in discover_course_urls(starting_url, headless=headless):
        try:
            manifest = extract_course_manifest(course_url, headless=headless)
        except Exception as exc:
            print(f"Skipping {course_url}: {exc}", file=sys.stderr)
            continue
        else:
            output_path = manifests_dir / f"{manifest.slug}.yaml"
            output_path.write_text(
                yaml.safe_dump(
                    manifest.model_dump(),
                    sort_keys=False,
                    allow_unicode=False,
                ),
                encoding="utf-8",
            )
            manifests.append(manifest)
    return manifests

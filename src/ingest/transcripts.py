"""Video transcript extraction and HTTP navigation helpers."""
from __future__ import annotations
import json
import time
from pathlib import Path
from playwright.sync_api import sync_playwright
from datacamp_revise.models import ExerciseItem, TranscriptSegment, VideoTranscript
from datacamp_revise.ingest.outline import normalize_datacamp_url


def is_login_redirect(url: str) -> bool:
    """Execute is login redirect.

    Args:
        url (str): Description of url.

    Returns:
        bool: The operation result.
    """
    lowered = url.lower()
    return (
        "app.datacamp.com/login" in lowered
        or "/login" in lowered
        or "/users/sign-in" in lowered
    )


def should_skip_http_status(status: int | None) -> bool:
    """Execute should skip http status.

    Args:
        status (int | None): Description of status.

    Returns:
        bool: The operation result.
    """
    return status is not None and status >= 400


def fetch_video_transcript(
    item: ExerciseItem,
    cache_path: Path,
    storage_state: str | None = None,
    headless: bool = True,
    polite_delay_sec: float = 1.5,
) -> VideoTranscript | None:
    """Execute fetch video transcript.

    Args:
        item (ExerciseItem): Description of item.
        cache_path (Path): Description of cache path.
        storage_state (str | None): Description of storage state.
        headless (bool): Description of headless.
        polite_delay_sec (float): Description of polite delay sec.

    Returns:
        VideoTranscript | None: The operation result.
    """
    if cache_path.exists():
        return VideoTranscript.model_validate_json(cache_path.read_text(encoding="utf-8"))

    captured_payloads: list[dict] = []
    segments: list[TranscriptSegment] = []
    public_url = normalize_datacamp_url(item.url)

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context()
        page = context.new_page()

        def handle_response(response):
            """Execute handle response.

            Args:
                response (object): Description of response.
            """
            url = response.url.lower()
            if "transcript" in url and response.status == 200:
                try:
                    data = response.json()
                    captured_payloads.append(data)
                except Exception:
                    pass

        page.on("response", handle_response)
        response = page.goto(public_url, wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_timeout(3_000)

        if should_skip_http_status(response.status if response is not None else None):
            browser.close()
            return None
        if is_login_redirect(page.url):
            browser.close()
            return None

        # Ensure Transcript panel is open if collapsed
        toggle = page.locator("button:has-text('Transcript')").first
        if toggle.count() > 0:
            try:
                toggle.click(timeout=3000)
                page.wait_for_timeout(800)
            except Exception:
                pass

        raw_segments = page.evaluate(
            """() => {
                const results = [];
                const panel = document.querySelector('[class*="transcript"], [data-testid*="transcript"]')
                    || document.querySelector('[role="tabpanel"]')
                    || document.body;
                const blocks = panel.querySelectorAll('[class*="segment"], [class*="transcript-item"], li');
                for (const el of blocks) {
                    const txt = (el.innerText || '').trim();
                    if (!txt) continue;
                    const timeMatch = txt.match(/\\b\\d{1,2}:\\d{2}\\s*-\\s*\\d{1,2}:\\d{2}\\b/);
                    const lines = txt.split('\\n').map(s => s.trim()).filter(Boolean);
                    if (timeMatch || lines.length >= 2) {
                        results.push({
                            heading: lines[0] || '',
                            timestamp: timeMatch ? timeMatch[0] : '',
                            text: lines.slice(timeMatch ? 1 : 0).join(' ')
                        });
                    }
                }
                return results;
            }"""
        )
        browser.close()

    for seg in raw_segments:
        segments.append(TranscriptSegment(**seg))

    if not segments and captured_payloads:
        segments.append(
            TranscriptSegment(
                heading="Raw XHR Transcript",
                timestamp="",
                text=json.dumps(captured_payloads)[:15000],
            )
        )
    if not segments:
        return None

    transcript = VideoTranscript(
        chapter_number=item.chapter_number,
        exercise_index=item.exercise_index,
        title=item.title,
        url=public_url,
        segments=segments,
    )

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
    time.sleep(polite_delay_sec)
    return transcript
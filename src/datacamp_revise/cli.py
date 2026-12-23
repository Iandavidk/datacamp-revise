"""Command-line interface for the DataCamp revision pipeline."""
from __future__ import annotations
import json
from dotenv import load_dotenv
from pathlib import Path
import typer
import yaml
from datacamp_revise.export.markdown_anki import write_markdown_and_anki
from datacamp_revise.export.notebooks import generate_course_notebooks
from datacamp_revise.export.html import build_static_site
from datacamp_revise.ingest.outline import fetch_course_outline
from datacamp_revise.ingest.slides import download_and_parse_chapter_slides
from datacamp_revise.ingest.transcripts import fetch_video_transcript
from datacamp_revise.ingest.catalog import discover_datacamp_courses
from datacamp_revise.models import ChapterBundle, ChapterRevision, CourseManifest, ExerciseItem
from datacamp_revise.synthesize.llm import (
    chapter_bundle_has_source_content,
    synthesize_chapter,
    synthesize_course,
)
from datacamp_revise.synthesize.providers import create_text_provider

load_dotenv()

app = typer.Typer(help="DataCamp revision pipeline: transcripts + slides -> LLM guide + notebooks.")

OUTLINE_CACHE_VERSION = 1


def _option_value(value, default):
    """Resolve a Typer default when a command function is called directly."""
    return default if isinstance(value, typer.models.OptionInfo) else value


def load_outline_cache(path: Path) -> tuple[list[ExerciseItem], bool]:
    """Load an outline cache and report whether it uses the legacy format."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != OUTLINE_CACHE_VERSION:
        return (
            [ExerciseItem.model_validate(x) for x in data]
            if isinstance(data, list)
            else [],
            True,
        )

    items = data.get("items")
    if not isinstance(items, list):
        return [], True
    return [ExerciseItem.model_validate(x) for x in items], False


def write_outline_cache(path: Path, items: list[ExerciseItem]) -> None:
    """Write an outline cache using the current schema."""
    if not items:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "version": OUTLINE_CACHE_VERSION,
                "items": [item.model_dump() for item in items],
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_manifest(path: Path) -> CourseManifest:
    """Execute load manifest.

    Args:
        path (Path): Description of path.

    Returns:
        CourseManifest: The operation result.
    """
    return CourseManifest.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_pipeline_cfg(path: Path) -> dict:
    """Execute load pipeline cfg.

    Args:
        path (Path): Description of path.

    Returns:
        dict: The operation result.
    """
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


@app.command()
def run(
    manifest_path: Path = typer.Option(..., "--manifest", "-m", exists=True),
    config_path: Path = typer.Option(Path("config/pipeline.yaml"), "--config", "-c"),
    data_root: Path = typer.Option(Path("data"), "--data-root"),
    output_root: Path = typer.Option(Path("output"), "--output-root"),
    build_site_output: bool = typer.Option(True, "--build-site/--no-build-site"),
    headless: bool = typer.Option(True, "--headless/--no-headless"),
    provider: str | None = typer.Option(None, "--provider"),
    map_model: str | None = typer.Option(None, "--map-model"),
    reduce_model: str | None = typer.Option(None, "--reduce-model"),
):
    """Execute run.

    Args:
        manifest_path (Path): Description of manifest path.
        config_path (Path): Description of config path.
        data_root (Path): Description of data root.
        output_root (Path): Description of output root.
        headless (bool): Description of headless.
        provider (str | None): Description of provider.
        map_model (str | None): Description of map model.
        reduce_model (str | None): Description of reduce model.
    """
    config_path = _option_value(config_path, Path("config/pipeline.yaml"))
    data_root = _option_value(data_root, Path("data"))
    output_root = _option_value(output_root, Path("output"))
    build_site_output = _option_value(build_site_output, True)
    headless = _option_value(headless, True)
    provider = _option_value(provider, None)
    map_model = _option_value(map_model, None)
    reduce_model = _option_value(reduce_model, None)

    manifest = load_manifest(manifest_path)
    cfg = load_pipeline_cfg(config_path)
    storage_state = None

    course_data = data_root / manifest.slug
    course_out = output_root / manifest.slug

    # 1. Outline & transcripts
    outline_path = course_data / "raw" / "outline.json"
    if outline_path.exists():
        items, cache_is_legacy = load_outline_cache(outline_path)
        if cache_is_legacy or not items:
            reason = "Legacy outline cache" if cache_is_legacy else "Empty outline cache"
            typer.echo(
                f"{reason} at {outline_path}; refetching with Playwright.",
                err=True,
            )
            items = fetch_course_outline(manifest, storage_state=storage_state, headless=headless)
            write_outline_cache(outline_path, items)
    else:
        items = fetch_course_outline(manifest, storage_state=storage_state, headless=headless)
        write_outline_cache(outline_path, items)

    if not items:
        typer.echo(
            f"No course outline exercises found for {manifest.title}; "
            f"the outline was not cached.",
            err=True,
        )

    chapters_map: dict[int, ChapterBundle] = {}
    for item in items:
        ch_num = item.chapter_number
        bundle = chapters_map.setdefault(
            ch_num,
            ChapterBundle(chapter_number=ch_num, chapter_title=item.chapter_title),
        )
        if item.is_video:
            t_cache = course_data / "raw" / "transcripts" / f"ch{ch_num:02d}_ex{item.exercise_index:02d}.json"
            transcript = fetch_video_transcript(
                item,
                t_cache,
                storage_state=storage_state,
                headless=headless,
            )
            if transcript is not None:
                bundle.transcripts.append(transcript)

    # 2. Slides (stop on first 404)
    for ch_num in range(1, manifest.max_chapters + 1):
        pdf_path = course_data / "raw" / "slides" / f"chapter{ch_num}.pdf"
        img_dir = course_data / "raw" / "slides" / "rendered"
        downloaded_pdf, slides = download_and_parse_chapter_slides(manifest, ch_num, pdf_path, img_dir)
        if downloaded_pdf is None:
            break
        bundle = chapters_map.setdefault(ch_num, ChapterBundle(chapter_number=ch_num, chapter_title=f"Chapter {ch_num}"))
        bundle.pdf_path = str(downloaded_pdf)
        bundle.slides = slides

    # 3. Map-Reduce LLM synthesis
    llm_cfg = cfg.get("llm", cfg)
    provider_name = provider or llm_cfg.get("provider", "gemini")
    map_model_name = map_model or llm_cfg.get("map_model", "gemini-3.5-flash-lite")
    reduce_model_name = reduce_model or llm_cfg.get("reduce_model", map_model_name)
    client = create_text_provider(
        provider_name,
        api_key=llm_cfg.get("api_key"),
        base_url=llm_cfg.get("base_url"),
        max_output_tokens=llm_cfg.get("max_output_tokens"),
    )

    chapter_revisions: list[ChapterRevision] = []
    for ch_num in sorted(chapters_map.keys()):
        bundle = chapters_map[ch_num]
        if not chapter_bundle_has_source_content(bundle):
            typer.echo(
                f"Skipping Chapter {ch_num}: no slide or transcript source text.",
                err=True,
            )
            continue

        parsed_path = course_data / "parsed" / f"chapter_{ch_num:02d}.json"
        parsed_path.parent.mkdir(parents=True, exist_ok=True)
        parsed_path.write_text(bundle.model_dump_json(indent=2), encoding="utf-8")

        rev = synthesize_chapter(
            client=client,
            model=map_model_name,
            course_title=manifest.title,
            course_code=manifest.course_code,
            bundle=bundle,
            cache_path=course_data / "synthesized" / f"chapter_{ch_num:02d}_study_guide_v2.json",
            max_output_tokens=llm_cfg.get("max_output_tokens") or 32768,
        )
        chapter_revisions.append(rev)

    if not chapter_revisions:
        typer.echo(
            f"No source material found for {manifest.title}; no LLM synthesis or export was run.",
            err=True,
        )
        raise typer.Exit(code=1)

    course_rev = synthesize_course(
        client=client,
        model=reduce_model_name,
        course_title=manifest.title,
        course_code=manifest.course_code,
        chapters=chapter_revisions,
        cache_path=course_data / "synthesized" / "course_summary_study_guide_v2.json",
        max_output_tokens=llm_cfg.get("max_output_tokens") or 32768,
    )

    # 4. Export Markdown, Anki CSV, and runnable Jupyter notebooks
    write_markdown_and_anki(course_rev, course_out)
    generate_course_notebooks(course_rev, course_out / "notebooks")
    if build_site_output:
        build_static_site(
            output_root,
            manifests_dir=manifest_path.parent,
            site_root=output_root / "site",
        )
    typer.echo(f"Completed revision artifacts for {manifest.title} -> {course_out}")


@app.command()
def discover(
    manifests_dir: Path = typer.Option(Path("config/courses"), "--manifests-dir"),
    starting_url: str = typer.Option(
        "https://www.datacamp.com/courses-all",
        "--starting-url",
    ),
    headless: bool = typer.Option(True, "--headless/--no-headless"),
):
    """Crawl the DataCamp catalog and generate course manifest YAML files."""
    manifests_dir = _option_value(manifests_dir, Path("config/courses"))
    starting_url = _option_value(
        starting_url,
        "https://www.datacamp.com/courses-all",
    )
    headless = _option_value(headless, True)

    try:
        manifests = discover_datacamp_courses(
            manifests_dir,
            starting_url=starting_url,
            headless=headless,
        )
    except Exception as exc:
        typer.echo(f"Course discovery failed: {exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(
        f"Generated {len(manifests)} course manifest(s) in {manifests_dir}"
    )


@app.command()
def batch(
    manifests_dir: Path = typer.Option(Path("config/courses"), "--manifests-dir"),
    config_path: Path = typer.Option(Path("config/pipeline.yaml"), "--config", "-c"),
    data_root: Path = typer.Option(Path("data"), "--data-root"),
    output_root: Path = typer.Option(Path("output"), "--output-root"),
    build_site_output: bool = typer.Option(True, "--build-site/--no-build-site"),
    headless: bool = typer.Option(True, "--headless/--no-headless"),
    provider: str | None = typer.Option(None, "--provider"),
    map_model: str | None = typer.Option(None, "--map-model"),
    reduce_model: str | None = typer.Option(None, "--reduce-model"),
):
    """Execute batch.

    Args:
        manifests_dir (Path): Description of manifests dir.
        config_path (Path): Description of config path.
        data_root (Path): Description of data root.
        output_root (Path): Description of output root.
        headless (bool): Description of headless.
        provider (str | None): Description of provider.
        map_model (str | None): Description of map model.
        reduce_model (str | None): Description of reduce model.
    """
    manifests_dir = _option_value(manifests_dir, Path("config/courses"))
    config_path = _option_value(config_path, Path("config/pipeline.yaml"))
    data_root = _option_value(data_root, Path("data"))
    output_root = _option_value(output_root, Path("output"))
    build_site_output = _option_value(build_site_output, True)
    headless = _option_value(headless, True)
    provider = _option_value(provider, None)
    map_model = _option_value(map_model, None)
    reduce_model = _option_value(reduce_model, None)

    failures = 0
    for manifest_file in sorted(manifests_dir.glob("*.yaml")):
        typer.echo(f"=== Running {manifest_file.name} ===")
        try:
            run(
                manifest_path=manifest_file,
                config_path=config_path,
                data_root=data_root,
                output_root=output_root,
                build_site_output=False,
                headless=headless,
                provider=provider,
                map_model=map_model,
                reduce_model=reduce_model,
            )
        except Exception as exc:
            failures += 1
            typer.echo(f"!!! Failed {manifest_file.name}: {exc}", err=True)

    if build_site_output:
        courses = build_static_site(
            output_root,
            manifests_dir=manifests_dir,
            site_root=output_root / "site",
        )
        typer.echo(f"Built HTML site with {len(courses)} course(s) -> {output_root / 'site'}")

    if failures:
        typer.echo(f"Batch completed with {failures} failure(s).")
        raise typer.Exit(code=1)


@app.command()
def site(
    manifests_dir: Path = typer.Option(Path("config/courses"), "--manifests-dir"),
    output_root: Path = typer.Option(Path("output"), "--output-root"),
    site_root: Path | None = typer.Option(None, "--site-root"),
):
    """Build the static HTML site from completed course artifacts."""
    manifests_dir = _option_value(manifests_dir, Path("config/courses"))
    output_root = _option_value(output_root, Path("output"))
    site_root = _option_value(site_root, None)
    destination = Path(site_root) if site_root is not None else output_root / "site"
    courses = build_static_site(
        output_root,
        manifests_dir=manifests_dir,
        site_root=destination,
    )
    typer.echo(f"Built HTML site with {len(courses)} course(s) -> {destination}")


if __name__ == "__main__":
    app()
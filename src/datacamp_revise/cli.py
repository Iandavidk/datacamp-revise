"""Command-line interface for the DataCamp revision pipeline."""
from __future__ import annotations
import json
from dotenv import load_dotenv
from pathlib import Path
import typer
import yaml
from datacamp_revise.export.markdown_anki import write_markdown_and_anki
from datacamp_revise.export.notebooks import generate_course_notebooks
from datacamp_revise.ingest.outline import fetch_course_outline
from datacamp_revise.ingest.slides import download_and_parse_chapter_slides
from datacamp_revise.ingest.transcripts import fetch_video_transcript
from datacamp_revise.models import ChapterBundle, ChapterRevision, CourseManifest
from datacamp_revise.synthesize.llm import synthesize_chapter, synthesize_course
from datacamp_revise.synthesize.providers import create_text_provider

load_dotenv()

app = typer.Typer(help="DataCamp revision pipeline: transcripts + slides -> LLM guide + notebooks.")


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
    manifest = load_manifest(manifest_path)
    cfg = load_pipeline_cfg(config_path)
    storage_state = None

    course_data = data_root / manifest.slug
    course_out = output_root / manifest.slug

    # 1. Outline & transcripts
    outline_path = course_data / "raw" / "outline.json"
    if outline_path.exists():
        from datacamp_revise.models import ExerciseItem
        items = [ExerciseItem.model_validate(x) for x in json.loads(outline_path.read_text(encoding="utf-8"))]
        if not items:
            items = fetch_course_outline(manifest, storage_state=storage_state, headless=headless)
            if items:
                outline_path.parent.mkdir(parents=True, exist_ok=True)
                outline_path.write_text(json.dumps([i.model_dump() for i in items], indent=2), encoding="utf-8")
    else:
        items = fetch_course_outline(manifest, storage_state=storage_state, headless=headless)
        outline_path.parent.mkdir(parents=True, exist_ok=True)
        outline_path.write_text(json.dumps([i.model_dump() for i in items], indent=2), encoding="utf-8")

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
    )

    chapter_revisions: list[ChapterRevision] = []
    for ch_num in sorted(chapters_map.keys()):
        bundle = chapters_map[ch_num]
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
        )
        chapter_revisions.append(rev)

    course_rev = synthesize_course(
        client=client,
        model=reduce_model_name,
        course_title=manifest.title,
        course_code=manifest.course_code,
        chapters=chapter_revisions,
        cache_path=course_data / "synthesized" / "course_summary_study_guide_v2.json",
    )

    # 4. Export Markdown, Anki CSV, and runnable Jupyter notebooks
    write_markdown_and_anki(course_rev, course_out)
    generate_course_notebooks(course_rev, course_out / "notebooks")
    typer.echo(f"Completed revision artifacts for {manifest.title} -> {course_out}")


@app.command()
def batch(
    manifests_dir: Path = typer.Option(Path("config/courses"), "--manifests-dir"),
):
    """Execute batch.

    Args:
        manifests_dir (Path): Description of manifests dir.
    """
    for manifest_file in sorted(manifests_dir.glob("*.yaml")):
        typer.echo(f"=== Running {manifest_file.name} ===")
        run(manifest_path=manifest_file)


if __name__ == "__main__":
    app()
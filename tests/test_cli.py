"""Tests for direct and batch CLI invocation behavior."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import typer

from datacamp_revise.cli import (
    OUTLINE_CACHE_VERSION,
    _option_value,
    batch,
    discover,
    load_outline_cache,
    run,
    site,
    write_outline_cache,
)
from datacamp_revise.models import ExerciseItem


class SourceLayoutTests(unittest.TestCase):
    def test_duplicate_top_level_modules_are_not_committed(self):
        src_dir = Path(__file__).resolve().parents[1] / "src"
        duplicate_dirs = {
            name
            for name in ("ingest", "export", "synthesize")
            if (src_dir / name).is_dir()
        }
        self.assertFalse(
            duplicate_dirs,
            f"Stale duplicate module directories remain: {sorted(duplicate_dirs)}",
        )


class CliBatchTests(unittest.TestCase):
    def test_discover_generates_catalog_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifests_dir = Path(tmp) / "courses"
            manifest = mock.Mock()
            with mock.patch(
                "datacamp_revise.cli.discover_datacamp_courses",
                return_value=[manifest],
            ) as discover_mock:
                discover(
                    manifests_dir=manifests_dir,
                    starting_url="https://www.datacamp.com/courses-all",
                    headless=False,
                )

            discover_mock.assert_called_once_with(
                manifests_dir,
                starting_url="https://www.datacamp.com/courses-all",
                headless=False,
            )

    def test_site_command_builds_static_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifests_dir = root / "config"
            output_root = root / "output"
            manifests_dir.mkdir()
            output_root.mkdir()

            with mock.patch("datacamp_revise.cli.build_static_site", return_value=[] ) as build_mock:
                site(
                    manifests_dir=manifests_dir,
                    output_root=output_root,
                    site_root=root / "public",
                )

            build_mock.assert_called_once_with(
                output_root,
                manifests_dir=manifests_dir,
                site_root=root / "public",
            )

    def test_outline_cache_round_trips_versioned_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "outline.json"
            item = ExerciseItem(
                chapter_number=1,
                chapter_title="Intro",
                chapter_slug="intro",
                exercise_index=2,
                title="Video exercise",
                exercise_type="video",
                is_video=True,
                url="https://example.com/course/ex?ex=2",
            )

            write_outline_cache(cache_path, [item])

            data = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], OUTLINE_CACHE_VERSION)
            items, is_legacy = load_outline_cache(cache_path)
            self.assertFalse(is_legacy)
            self.assertEqual(items, [item])

    def test_legacy_outline_cache_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "outline.json"
            cache_path.write_text(
                '[{"chapter_number": 1, "chapter_title": "Intro", '
                '"chapter_slug": "intro", "exercise_index": 1, '
                '"title": "Legacy", "exercise_type": "unknown", '
                '"is_video": false, "url": "https://example.com/ex"}]',
                encoding="utf-8",
            )

            items, is_legacy = load_outline_cache(cache_path)

            self.assertTrue(is_legacy)
            self.assertEqual(items[0].exercise_type, "unknown")

    def test_write_outline_cache_does_not_write_empty_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_path = Path(tmp) / "outline.json"

            write_outline_cache(cache_path, [])

            self.assertFalse(cache_path.exists())

    def test_option_value_replaces_typer_defaults(self):
        default = Path("config/pipeline.yaml")
        option = typer.Option(default, "--config", "-c")

        self.assertEqual(_option_value(option, default), default)
        self.assertEqual(_option_value(default, default), default)

    def test_batch_forwards_options_and_continues_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifests_dir = Path(tmp)
            (manifests_dir / "a.yaml").write_text("slug: a", encoding="utf-8")
            (manifests_dir / "b.yaml").write_text("slug: b", encoding="utf-8")

            def process(**kwargs):
                if kwargs["manifest_path"].name == "a.yaml":
                    raise RuntimeError("course failed")

            with (
                mock.patch("datacamp_revise.cli.run", side_effect=process) as run_mock,
                mock.patch("datacamp_revise.cli.build_static_site", return_value=[]) as build_mock,
            ):
                with self.assertRaises(typer.Exit) as exit_context:
                    batch(
                        manifests_dir=manifests_dir,
                        config_path=Path("custom/pipeline.yaml"),
                        data_root=Path("custom-data"),
                        output_root=Path("custom-output"),
                        headless=False,
                        provider="openai",
                        map_model="map-model",
                        reduce_model="reduce-model",
                    )

            self.assertEqual(exit_context.exception.exit_code, 1)
            self.assertEqual(run_mock.call_count, 2)
            build_mock.assert_called_once_with(
                Path("custom-output"),
                manifests_dir=manifests_dir,
                site_root=Path("custom-output") / "site",
            )
            for call in run_mock.call_args_list:
                kwargs = call.kwargs
                self.assertEqual(kwargs["config_path"], Path("custom/pipeline.yaml"))
                self.assertEqual(kwargs["data_root"], Path("custom-data"))
                self.assertEqual(kwargs["output_root"], Path("custom-output"))
                self.assertFalse(kwargs["headless"])
                self.assertEqual(kwargs["provider"], "openai")
                self.assertEqual(kwargs["map_model"], "map-model")
                self.assertEqual(kwargs["reduce_model"], "reduce-model")

    def test_run_signals_failure_when_no_chapter_has_source_material(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "course.yaml"
            manifest_path.write_text(
                "slug: empty-course\n"
                "title: Empty Course\n"
                "course_code: 123\n"
                "course_url: https://example.com/course\n"
                "campus_base_url: https://example.com\n"
                "max_chapters: 0\n",
                encoding="utf-8",
            )

            with (
                mock.patch(
                    "datacamp_revise.cli.fetch_course_outline",
                    return_value=[],
                ),
                mock.patch("datacamp_revise.cli.create_text_provider") as provider_mock,
            ):
                with self.assertRaises(typer.Exit) as exit_context:
                    run(
                        manifest_path=manifest_path,
                        config_path=root / "missing.yaml",
                        data_root=root / "data",
                        output_root=root / "output",
                        headless=True,
                        provider=None,
                        map_model=None,
                        reduce_model=None,
                    )

            self.assertEqual(exit_context.exception.exit_code, 1)
            provider_mock.assert_called_once()
            cache_path = root / "data" / "empty-course" / "raw" / "outline.json"
            self.assertFalse(cache_path.exists())

    def test_run_refetches_current_empty_outline_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "course.yaml"
            manifest_path.write_text(
                "slug: empty-course\n"
                "title: Empty Course\n"
                "course_code: 123\n"
                "course_url: https://example.com/course\n"
                "campus_base_url: https://example.com\n"
                "max_chapters: 0\n",
                encoding="utf-8",
            )
            cache_path = root / "data" / "empty-course" / "raw" / "outline.json"
            cache_path.parent.mkdir(parents=True)
            cache_path.write_text(
                json.dumps({"version": OUTLINE_CACHE_VERSION, "items": []}),
                encoding="utf-8",
            )

            with (
                mock.patch(
                    "datacamp_revise.cli.fetch_course_outline",
                    return_value=[],
                ) as fetch_mock,
                mock.patch("datacamp_revise.cli.create_text_provider"),
            ):
                with self.assertRaises(typer.Exit) as exit_context:
                    run(
                        manifest_path=manifest_path,
                        config_path=root / "missing.yaml",
                        data_root=root / "data",
                        output_root=root / "output",
                        headless=True,
                        provider=None,
                        map_model=None,
                        reduce_model=None,
                    )

            self.assertEqual(exit_context.exception.exit_code, 1)
            fetch_mock.assert_called_once()
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(cache_data["version"], OUTLINE_CACHE_VERSION)
            self.assertEqual(cache_data["items"], [])

    def test_run_does_not_replace_legacy_cache_when_fetch_is_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / "course.yaml"
            manifest_path.write_text(
                "slug: empty-course\n"
                "title: Empty Course\n"
                "course_code: 123\n"
                "course_url: https://example.com/course\n"
                "campus_base_url: https://example.com\n"
                "max_chapters: 0\n",
                encoding="utf-8",
            )
            cache_path = root / "data" / "empty-course" / "raw" / "outline.json"
            cache_path.parent.mkdir(parents=True)
            cache_path.write_text("[]", encoding="utf-8")

            with (
                mock.patch(
                    "datacamp_revise.cli.fetch_course_outline",
                    return_value=[],
                ) as fetch_mock,
                mock.patch("datacamp_revise.cli.create_text_provider"),
            ):
                with self.assertRaises(typer.Exit):
                    run(
                        manifest_path=manifest_path,
                        config_path=root / "missing.yaml",
                        data_root=root / "data",
                        output_root=root / "output",
                        headless=True,
                        provider=None,
                        map_model=None,
                        reduce_model=None,
                    )

            fetch_mock.assert_called_once()
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(cache_data, [])


if __name__ == "__main__":
    unittest.main()

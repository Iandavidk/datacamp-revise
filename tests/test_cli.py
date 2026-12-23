"""Tests for direct and batch CLI invocation behavior."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import typer

from datacamp_revise.cli import _option_value, batch, run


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

            with mock.patch("datacamp_revise.cli.run", side_effect=process) as run_mock:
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


if __name__ == "__main__":
    unittest.main()

# DataCamp Revise

> Turn DataCamp course slides and video transcripts into polished revision guides, Jupyter notebooks, and Anki-ready flashcards.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Google Gemini](https://img.shields.io/badge/Google-Gemini-4285F4?logo=google&logoColor=white)](https://ai.google.dev/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](License)

## Why DataCamp Revise?

DataCamp Revise is a local-first course study pipeline. It combines a course outline, chapter slide decks, and video transcripts, Then uses an AI provider to produce exam-ready, consistent study materials.

The pipeline generates three kinds of output:

- A **complete chapter study guide** that integrates slide decks and video transcripts into an approximately 20-30 page, 8,000-12,000-word chapter guide with mental models, worked examples, pitfalls, and active recall questions.
- A **runnable Jupyter notebook** for every chapter.
- An **Anki CSV** containing concise flashcards with course and chapter tags.
- A **static HTML website** with a course homepage and clickable course/chapter navigation.

---

## Included Example

The repository includes generated material for **Developing Python Packages**:

- [Course revision guide](output/developing-python-packages/COURSE_REVISION.md)
- [Chapter guides](output/developing-python-packages/chapters/)
- [Runnable notebooks](output/developing-python-packages/notebooks/)
- [Anki flashcards](output/developing-python-packages/anki_flashcards.csv)

## How It Works

```text
Course manifest
      |
      v
DataCamp outline + slide PDFs + video transcripts
      |
      v
Cached, normalized JSON in data/<course>/
      |
      v
AI provider chapter synthesis (map)
      |
      v
AI provider course synthesis (reduce)
      |
      v
Markdown + Anki CSV + Jupyter notebooks
                  |
                  v
          Static HTML website
```

The pipeline is resilient and resumable:

- Raw outlines, transcripts, and slide PDFs are cached.
- Chapter and course responses from Gemini are cached.
- Existing cached artifacts are reused instead of regenerated.
- PDF text is extracted directly; low-text pages are rendered and sent to the configured provider as vision images.
- Chapter synthesis is capped at eight vision slide images per chapter.

---

## Features

- **Two-stage synthesis**: creates chapter revisions first, then produces a cross-chapter summary and cheatsheet.
- **Slide-grounded answers**: slide content is treated as the source of truth for names, commands, and API paths.
- **Rerunnable pipeline**: caches raw and synthesized data to minimize network requests and model calls.
- **Authenticated course support**: optionally reuse a Playwright storage-state file for courses that require login.
- **Multiple exports**: Markdown, CSV, and `.ipynb` outputs from one revision model.
- **Batch processing**: run every course manifest in `config/courses/`.
- **Vision fallback**: handles slide pages that contain little or no extractable text.

---

## Requirements

- Windows, macOS, or Linux
- Python 3.11 or newer
- An API key for at least one supported AI provider
- Network access for DataCamp course data and the selected AI provider
- Chromium installed through Playwright

---

## Quick Start

### 1. Clone and enter the project

```powershell
git clone <repository-url>
cd datacamp-revise
```

### 2. Create a virtual environment

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m playwright install chromium
```

Python 3.11 or newer is supported; the example above uses Python 3.13.

### 3. Configure credentials

Copy the example environment file:

```powershell
Copy-Item .env.example .env
```

Then replace the placeholder values:

```dotenv
# GEMINI_API_KEY=your-gemini-api-key
# OPENAI_API_KEY=your-openai-api-key
# ANTHROPIC_API_KEY=your-anthropic-api-key
# DEEPSEEK_API_KEY=your-deepseek-api-key
# KIMI_API_KEY=your-kimi-api-key
DATACAMP_STORAGE_STATE=data/.auth/datacamp_state.json
```

`DATACAMP_STORAGE_STATE` is optional. Omit it or leave it blank for courses that do not require authentication.

> Keep `.env` private. Never commit API keys or browser storage-state files.

### 4. Run the included course

```powershell
datacamp-revise run --manifest config/courses/developing-python-packages.yaml
```

Use visible browser mode while debugging DataCamp page or transcript extraction:

```powershell
datacamp-revise run --manifest config/courses/developing-python-packages.yaml --no-headless
```

### 5. Explore the results

Open:

- `output/developing-python-packages/COURSE_REVISION.md`
- `output/developing-python-packages/chapters/`
- `output/developing-python-packages/notebooks/`
- `output/developing-python-packages/anki_flashcards.csv`
- `output/site/index.html`

---

## CLI Reference

### Generate one course

```powershell
datacamp-revise run --manifest config/courses/developing-python-packages.yaml
```

Custom roots and model configuration are supported:

```powershell
datacamp-revise run `
  --manifest config/courses/developing-python-packages.yaml `
  --config config/pipeline.yaml `
  --data-root data `
  --output-root output
```

Options:

| Option | Default | Purpose |
| --- | --- | --- |
| `--manifest`, `-m` | Required | Course manifest YAML file |
| `--config`, `-c` | `config/pipeline.yaml` | AI provider and model configuration |
| `--data-root` | `data` | Raw, parsed, and synthesis cache root |
| `--output-root` | `output` | Generated artifact root |
| `--build-site` / `--no-build-site` | Enabled | Rebuild the static HTML site after export |
| `--headless` / `--no-headless` | Headless | Controls the Playwright browser |
| `--provider` | `gemini` | AI provider: Gemini, OpenAI, Anthropic/Claude, DeepSeek, Kimi, or OpenAI-compatible |
| `--map-model` | Configured/default | Model used for chapter synthesis |
| `--reduce-model` | Configured/map model | Model used for course synthesis |

### Discover all course manifests

```powershell
datacamp-revise discover --manifests-dir config/courses
```

The discovery command pages through `https://www.datacamp.com/courses-all`,
visits each course, switches to **Classic Format** when that toggle is present,
and writes one YAML manifest per course. Use `--no-headless` to watch the browser
for debugging.

### Process every course manifest

```powershell
datacamp-revise batch --manifests-dir config/courses
```

The batch command runs each `*.yaml` file in the manifest directory. It accepts
the same `--config`, `--data-root`, `--output-root`, `--headless`,
`--provider`, `--map-model`, and `--reduce-model` overrides as `run`. A failed
course is reported without preventing the remaining manifests from running.

### Build the HTML site from existing artifacts

```powershell
datacamp-revise site --manifests-dir config/courses --output-root output
```

Use `--site-root` to select a different destination:

```powershell
datacamp-revise site --site-root public
```

The generated homepage is `output/site/index.html`. It is rebuilt only from courses
that contain `COURSE_REVISION.md` and at least one `chapters/chapter_*.md` file.

Serve the static site locally:

```powershell
python -m http.server 8000 --directory output/site
```

Open `http://localhost:8000/unsupervised-learning-in-python/` to view the
Unsupervised Learning in Python revision site.

### Show built-in help

```powershell
datacamp-revise --help
datacamp-revise run --help
datacamp-revise batch --help
```

---

## Configuration

### Course manifest

Course manifests live in `config/courses/` and define the source and output slug for a course.

```yaml
slug: developing-python-packages
title: Developing Python Packages
course_code: 25708
course_url: https://www.datacamp.com/courses/developing-python-packages
campus_base_url: https://www.datacamp.com/campus/courses/developing-python-packages
slide_pdf_template: https://projector-video-pdf-converter.datacamp.com/{course_code}/chapter{chapter}.pdf
max_chapters: 12
language: en
```

To add a course, create a new YAML file in `config/courses/` using that structure.

### AI provider and models

`config/pipeline.yaml` controls the provider, map model, and reduce model:

```yaml
provider: gemini
map_model: gemini-3.5-flash-lite
reduce_model: gemini-3.5-flash-lite
```

The map model synthesizes each chapter; the reduce model creates the course-wide summary and cheatsheet.

To override the provider and models at runtime, use:

```powershell
python -m datacamp_revise.cli run --provider openai --map-model gpt-4o-mini --reduce-model gpt-4o-mini
```

Supported providers and environment variables:

| Provider | `provider` value | API key variable | Default models are supplied by your config |
| --- | --- | --- | --- |
| Google Gemini | `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | Gemini model name |
| OpenAI | `openai` | `OPENAI_API_KEY` | OpenAI model name |
| Anthropic / Claude | `anthropic` or `claude` | `ANTHROPIC_API_KEY` | Anthropic model name |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | DeepSeek model name |
| Kimi / Moonshot | `kimi` or `moonshot` | `KIMI_API_KEY` or `MOONSHOT_API_KEY` | Kimi model name |
| Custom OpenAI-compatible API | `openai_compatible` | `OPENAI_API_KEY` | Set `base_url` in the YAML config |

### Optional browser authentication

For protected DataCamp courses, create a Playwright browser storage state and set:

```dotenv
DATACAMP_STORAGE_STATE=data/.auth/datacamp_state.json
```

The pipeline warns and continues without authentication if the configured file does not exist.

---

## Project Structure

```text
datacamp-revise/
├── config/
│   ├── pipeline.yaml                 # Gemini model settings
│   └── courses/                      # One manifest per course
├── data/
│   └── <course-slug>/                # Cached source and synthesis data
├── output/
│   └── <course-slug>/                # Generated Markdown, CSV, and notebooks
├── src/datacamp_revise/
│   ├── cli.py                        # Typer commands
│   ├── models.py                     # Pydantic data models
│   ├── ingest/                       # Outlines, transcripts, and slide PDFs
│   ├── synthesize/                   # Gemini map/reduce synthesis
│   └── export/                       # Markdown, Anki, and notebook exporters
├── .env.example
└── pyproject.toml
```

### Course outline fallback

The course scraper discovers exercises by `ex=` links on the public course homepage. DataCamp
`app.datacamp.com/campus/courses/...?ex=<n>` links are converted to
`www.datacamp.com/campus/courses/...?ex=<n>` before navigation. This keeps public course
pages on the non-login DataCamp domain. Transcript extraction follows the normalized public
URL. HTTP 403, login redirects, and pages without transcript data are skipped so the pipeline
continues through the remaining `ex=` links.

Generated data follows this shape:

```text
data/<slug>/
├── raw/
│   ├── outline.json
│   ├── transcripts/
│   └── slides/
├── parsed/
└── synthesized/

output/<slug>/
├── COURSE_REVISION.md
├── anki_flashcards.csv
├── chapters/
└── notebooks/
```

---

## Generated Outputs

| Output | Description |
| --- | --- |
| `COURSE_REVISION.md` | Course summary, master cheatsheet, and chapter index |
| `chapters/*.md` | Per-chapter mental models, concepts, pitfalls, code, and recall Q&A |
| `notebooks/*.ipynb` | Per-chapter notebooks with markdown and code cells |
| `anki_flashcards.csv` | Import-ready Anki front, back, and tag columns |

Anki tags include the DataCamp course code and chapter number, for example:

```text
dc::25708 ch1
```

---

## Development

Install the project in editable mode:

```powershell
python -m pip install -e .
```

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```

Python modules, classes, and functions use Google-style docstrings. Public functions document
their arguments, return values, and relevant exceptions. Update docstrings when changing a
public API or behavior.

Run the CLI directly from source:

```powershell
python -m datacamp_revise.cli run --manifest config/courses/developing-python-packages.yaml
```

Run a focused pipeline with Playwright visible:

```powershell
datacamp-revise run -m config/courses/developing-python-packages.yaml --no-headless
```

Delete a course cache only when you intentionally want to regenerate that material:

```powershell
Remove-Item -Recurse -Force data/developing-python-packages
Remove-Item -Recurse -Force output/developing-python-packages
```

---

## Troubleshooting

### Missing API key

Set `GEMINI_API_KEY` in `.env`, or export `GOOGLE_API_KEY` as an alternative.

### Playwright browser not installed

Run:

```powershell
python -m playwright install chromium
```

### Course requires login

Provide a valid Playwright storage-state JSON file through `DATACAMP_STORAGE_STATE`.

### Cached output is stale

Remove only the relevant cache directory under `data/<slug>/synthesized/`, `data/<slug>/parsed/`, or `data/<slug>/raw/`, then rerun the pipeline.

### Chromium or course extraction behaves differently

Rerun with `--no-headless` to inspect the live browser state. No changes to the manifest or model are required for a normal headless rerun.

---

## License

This project is licensed under the [MIT License](License).

from __future__ import annotations
from pathlib import Path
from pydantic import BaseModel, Field


class CourseManifest(BaseModel):
    slug: str
    title: str
    course_code: int
    course_url: str
    campus_base_url: str
    slide_pdf_template: str = (
        "https://projector-video-pdf-converter.datacamp.com/{course_code}/chapter{chapter}.pdf"
    )
    max_chapters: int = 12
    language: str = "en"


class ExerciseItem(BaseModel):
    chapter_number: int
    chapter_title: str
    chapter_slug: str
    exercise_index: int
    title: str
    is_video: bool = True
    url: str


class TranscriptSegment(BaseModel):
    heading: str = ""
    timestamp: str = ""
    text: str


class VideoTranscript(BaseModel):
    chapter_number: int
    exercise_index: int
    title: str
    url: str
    segments: list[TranscriptSegment] = Field(default_factory=list)


class SlidePage(BaseModel):
    page_number: int
    text: str = ""
    image_path: str | None = None
    needs_vision: bool = False


class ChapterBundle(BaseModel):
    chapter_number: int
    chapter_title: str
    pdf_path: str | None = None
    slides: list[SlidePage] = Field(default_factory=list)
    transcripts: list[VideoTranscript] = Field(default_factory=list)


class CodeExample(BaseModel):
    title: str
    explanation: str
    code: str
    source_ref: str = ""


class Flashcard(BaseModel):
    front: str
    back: str
    tags: list[str] = Field(default_factory=list)


class ActiveRecallQa(BaseModel):
    q: str
    a: str


class ChapterRevision(BaseModel):
    chapter_number: int
    chapter_title: str
    study_guide_markdown: str = ""
    mental_model_summary: str
    key_concepts: list[str]
    common_pitfalls: list[str]
    code_examples: list[CodeExample]
    active_recall_qa: list[ActiveRecallQa]
    flashcards: list[Flashcard]


class CourseRevision(BaseModel):
    course_title: str
    course_code: int
    executive_summary: str
    cheatsheet_markdown: str
    chapters: list[ChapterRevision]
"""Pydantic data models for the DataCamp revision pipeline."""
from __future__ import annotations
from pathlib import Path
from pydantic import BaseModel, Field, field_validator


class CourseManifest(BaseModel):
    """The course manifest pydantic data model."""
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
    """The exercise item pydantic data model."""
    chapter_number: int
    chapter_title: str
    chapter_slug: str
    exercise_index: int
    title: str
    exercise_type: str = "unknown"
    is_video: bool = False
    url: str


class TranscriptSegment(BaseModel):
    """The transcript segment pydantic data model."""
    heading: str = ""
    timestamp: str = ""
    text: str


class VideoTranscript(BaseModel):
    """The video transcript pydantic data model."""
    chapter_number: int
    exercise_index: int
    title: str
    url: str
    segments: list[TranscriptSegment] = Field(default_factory=list)


class SlidePage(BaseModel):
    """The slide page pydantic data model."""
    page_number: int
    text: str = ""
    image_path: str | None = None
    needs_vision: bool = False


class ChapterBundle(BaseModel):
    """The chapter bundle pydantic data model."""
    chapter_number: int
    chapter_title: str
    pdf_path: str | None = None
    slides: list[SlidePage] = Field(default_factory=list)
    transcripts: list[VideoTranscript] = Field(default_factory=list)


class CodeExample(BaseModel):
    """The code example pydantic data model."""
    title: str
    explanation: str
    code: str
    source_ref: str = ""

    @field_validator("source_ref", mode="before")
    @classmethod
    def map_null_source_ref_to_default(cls, value):
        return "" if value is None else value


class Flashcard(BaseModel):
    """The flashcard pydantic data model."""
    front: str
    back: str
    tags: list[str] = Field(default_factory=list)

    @field_validator("tags", mode="before")
    @classmethod
    def map_null_tags_to_default(cls, value):
        return [] if value is None else value


class ActiveRecallQa(BaseModel):
    """The active recall qa pydantic data model."""
    q: str
    a: str


class ChapterRevision(BaseModel):
    """The chapter revision pydantic data model."""
    chapter_number: int
    chapter_title: str
    study_guide_markdown: str = ""
    mental_model_summary: str
    key_concepts: list[str]
    common_pitfalls: list[str]
    code_examples: list[CodeExample]
    active_recall_qa: list[ActiveRecallQa]
    flashcards: list[Flashcard]

    @field_validator("study_guide_markdown", mode="before")
    @classmethod
    def map_null_study_guide_to_default(cls, value):
        return "" if value is None else value


class CourseSummary(BaseModel):
    """LLM response model for course-level synthesis."""
    executive_summary: str
    cheatsheet_markdown: str


class CourseRevision(BaseModel):
    """The course revision pydantic data model."""
    course_title: str
    course_code: int
    executive_summary: str
    cheatsheet_markdown: str
    chapters: list[ChapterRevision]
"""Public code-to-image rendering API.

This module is the small interface layer for experiments.  It accepts one code
snippet, or two snippets for clone detection, plus a ratio and rendering
options.  Dataset reading and full-batch orchestration live outside this file.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, List, Optional, Sequence

from .light_render import (
    DEFAULT_SEGMENT_SEPARATOR,
    PYTHON_INDENT_STYLE,
    RenderConfig,
    RenderedCode,
    render_code,
    render_code_segments,
    save_rendered,
)


@dataclass
class SavedRender:
    """Paths and metadata returned when rendered images are saved to disk."""

    rendered: RenderedCode
    image_paths: List[str]
    output_dir: str
    normalized_text_path: Optional[str] = None


def make_render_config(ratio: int = 4, **config_kwargs: Any) -> RenderConfig:
    """Build a RenderConfig while keeping ratio validation in one public place."""
    return RenderConfig(ratio=ratio, **config_kwargs)


def render_code_images(
    codes: str | Sequence[str],
    ratio: Optional[int] = None,
    task: str = "code_completion",
    language: str = "python",
    *,
    config: Optional[RenderConfig] = None,
    separator_text: str = DEFAULT_SEGMENT_SEPARATOR,
    **config_kwargs: Any,
) -> RenderedCode:
    """Render one code snippet, or two snippets for clone detection, to images.

    Args:
        codes: A single code string or a sequence containing one or two code
            strings.  Two snippets are rendered on the same image stream with
            a full separator line between them, by default ``====``.
        ratio: Image-token budget target, from 1 to 8.  A ratio of 8 targets
            roughly one image token for every eight source-code text tokens.
        task: Task name. Supported final policies are ``code_completion``,
            ``code_qa`` and ``code_clone_detection``.
        language: Pygments language name, such as ``python``, ``java`` or ``c``.
        config: Optional RenderConfig.  When supplied, ``ratio`` and any
            ``config_kwargs`` override fields on this config.
        separator_text: Separator line between two clone snippets.
        **config_kwargs: RenderConfig fields such as ``tile_size``,
            ``margin_px``, ``max_font_size`` or ``python_indent_style``.
    """
    code_list = normalize_code_inputs(codes)
    render_config = apply_task_policy(
        resolve_config(ratio=ratio, config=config, config_kwargs=config_kwargs),
        task=task,
        language=language,
    )
    if normalize_task(task) == "code_clone_detection" and len(code_list) == 2:
        return render_code_segments_separately(code_list, language, render_config, separator_text)
    if len(code_list) == 1:
        return render_code(code_list[0], language, render_config)
    return render_code_segments(
        code_list,
        language,
        render_config,
        separator_text=separator_text,
    )


def render_code_images_to_dir(
    codes: str | Sequence[str],
    ratio: Optional[int] = None,
    task: str = "code_completion",
    language: str = "python",
    output_dir: str | Path = "outputs/api_render",
    stem: str = "sample",
    *,
    config: Optional[RenderConfig] = None,
    separator_text: str = DEFAULT_SEGMENT_SEPARATOR,
    save_normalized: bool = False,
    **config_kwargs: Any,
) -> SavedRender:
    """Render code and save PNG pages under ``output_dir``.

    The output directory receives the same token suffix convention used by the
    batch runner: page PNG filenames end in their expected image-token count.
    """
    rendered = render_code_images(
        codes,
        ratio=ratio,
        task=task,
        language=language,
        config=config,
        separator_text=separator_text,
        **config_kwargs,
    )
    output_path = Path(output_dir)
    image_paths = save_rendered(rendered, output_path, stem)
    normalized_text_path = None
    if save_normalized:
        normalized_text_path = output_path / f"{stem}_{rendered.actual_image_tokens}.txt"
        normalized_text_path.write_text(rendered.normalized_text, encoding="utf-8")
    return SavedRender(
        rendered=rendered,
        image_paths=image_paths,
        output_dir=str(output_path),
        normalized_text_path=str(normalized_text_path) if normalized_text_path else None,
    )


def render_code_segments_separately(
    codes: Sequence[str],
    language: str,
    config: RenderConfig,
    separator_text: str,
) -> RenderedCode:
    rendered_segments = [render_code(code, language, config) for code in codes]
    images = [image for rendered in rendered_segments for image in rendered.images]
    per_image_tokens = [
        token
        for rendered in rendered_segments
        for token in rendered.per_image_tokens
    ]
    text_tokens = sum(rendered.text_tokens for rendered in rendered_segments)
    target_image_tokens = sum(rendered.target_image_tokens for rendered in rendered_segments)
    actual_image_tokens = sum(per_image_tokens)
    fill_rates = [rendered.fill_rate for rendered in rendered_segments]
    return RenderedCode(
        images=images,
        normalized_text=f"\n{separator_text}\n".join(rendered.normalized_text for rendered in rendered_segments),
        text_tokens=text_tokens,
        target_image_tokens=target_image_tokens,
        per_image_tokens=per_image_tokens,
        actual_image_tokens=actual_image_tokens,
        token_ratio=actual_image_tokens / text_tokens if text_tokens else 0.0,
        width=max((rendered.width for rendered in rendered_segments), default=0),
        height=max((rendered.height for rendered in rendered_segments), default=0),
        font_size=min((rendered.font_size for rendered in rendered_segments), default=config.min_font_size),
        page_count=len(images),
        fill_rate=sum(fill_rates) / len(fill_rates) if fill_rates else 0.0,
        python_indent_style=config.python_indent_style,
    )


def normalize_code_inputs(codes: str | Sequence[str]) -> List[str]:
    if isinstance(codes, str):
        code_list = [codes]
    else:
        code_list = list(codes)
    if len(code_list) not in {1, 2}:
        raise ValueError("codes must contain exactly one snippet, or two snippets for clone detection")
    if not all(isinstance(code, str) and code.strip() for code in code_list):
        raise ValueError("each code snippet must be a non-empty string")
    return code_list


def normalize_task(task: str) -> str:
    value = (task or "code_completion").lower()
    if value in {"completion", "code_completion"}:
        return "code_completion"
    if value in {"qa", "code_qa"}:
        return "code_qa"
    if value in {"clone", "code_clone", "code_clone_detection"}:
        return "code_clone_detection"
    if value in {"summ", "summary", "summarization", "code_summarization"}:
        return "code_summarization"
    return value


def final_render_policy(task: str, language: str) -> str:
    task = normalize_task(task)
    language = (language or "").lower()
    if task in {"code_completion", "code_qa"}:
        return "indent_ln"
    if task == "code_clone_detection":
        if language in {"python", "py", "python3"}:
            return "indent"
        return "indent_ln"
    return "indent_ln"


def apply_task_policy(config: RenderConfig, task: str, language: str) -> RenderConfig:
    policy = final_render_policy(task, language)
    return replace(config, visible_newlines=(policy == "indent_ln"))


def resolve_config(
    ratio: Optional[int],
    config: Optional[RenderConfig],
    config_kwargs: dict[str, Any],
) -> RenderConfig:
    if config is None:
        return make_render_config(ratio=ratio if ratio is not None else 4, **config_kwargs)
    overrides = dict(config_kwargs)
    if ratio is not None:
        overrides["ratio"] = ratio
    return replace(config, **overrides) if overrides else config


__all__ = [
    "PYTHON_INDENT_STYLE",
    "RenderConfig",
    "RenderedCode",
    "SavedRender",
    "make_render_config",
    "final_render_policy",
    "render_code_images",
    "render_code_images_to_dir",
]

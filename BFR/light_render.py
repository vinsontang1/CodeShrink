"""Lightweight code-to-image rendering utilities.

This module is intentionally independent from the copied CodeOCR package.  It
keeps source-code line breaks out of the layout stream; line-break semantics are
rendered as visible ``\n`` text instead of forcing a new image line.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

try:
    import tiktoken

    TIKTOKEN_AVAILABLE = True
except ImportError:
    TIKTOKEN_AVAILABLE = False

try:
    from pygments import lex
    from pygments.lexers import get_lexer_by_name

    PYGMENTS_AVAILABLE = True
except ImportError:
    PYGMENTS_AVAILABLE = False


PYTHON_INDENT_STYLE = "markers"
PYTHON_INDENT_STYLES = {"markers", "braces", "none"}
INDENT_TOKEN = "<INDENT>"
DEDENT_TOKEN = "<DEDENT>"
VISIBLE_NEWLINE_TOKEN = r"\n"
DEFAULT_TILE_SIZE = 32
DEFAULT_TOKENS_PER_TILE = 1
METRIC_CHARS = "".join(chr(i) for i in range(32, 127)) + "，。；：？！【】（）《》“”‘’、·—…"

MODERN_THEME = {
    "Keyword": "#AF00DB",
    "Keyword.Declaration": "#0000FF",
    "Keyword.Type": "#0000FF",
    "Keyword.Constant": "#0000FF",
    "Operator.Word": "#0000FF",
    "Name.Function": "#795E26",
    "Name.Builtin": "#795E26",
    "Name.Class": "#267F99",
    "Name.Variable": "#001080",
    "Name.Attribute": "#001080",
    "Name": "#000000",
    "String": "#A31515",
    "String.Doc": "#008000",
    "Number": "#098658",
    "Comment": "#008000",
    "Operator": "#000000",
    "Punctuation": "#000000",
    "Error": "#FF0000",
}

LIGHT_THEME = {
    "Keyword": "#0000FF",
    "Name.Function": "#795E26",
    "Name.Builtin": "#795E26",
    "Name.Class": "#267F99",
    "Name": "#000000",
    "String": "#A31515",
    "String.Doc": "#008000",
    "Number": "#098658",
    "Comment": "#008000",
    "Operator": "#000000",
    "Punctuation": "#000000",
    "Error": "#FF0000",
}


ColoredToken = Tuple[str, str]
HARD_BREAK_TOKEN: ColoredToken = ("\n", "")
DEFAULT_SEGMENT_SEPARATOR = " "


@dataclass(frozen=True)
class RenderConfig:
    ratio: int = 4
    tile_size: int = DEFAULT_TILE_SIZE
    tokens_per_tile: int = DEFAULT_TOKENS_PER_TILE
    min_resolution: int = 256
    max_resolution: int = 4096
    python_indent_style: str = PYTHON_INDENT_STYLE
    syntax_highlight: bool = True
    theme: str = "modern"
    min_font_size: int = 1
    max_font_size: int = 96
    line_height: float = 1.18
    margin_px: int = 0
    aspect_ratio: float = 1.6
    bg_color: str = "white"
    text_color: str = "#000000"
    visible_newlines: bool = True


@dataclass(frozen=True)
class RenderPlan:
    width: int
    height: int
    font_size: int
    page_count: int
    fill_rate: float


@dataclass(frozen=True)
class FontMetrics:
    font_size: int
    char_widths: Dict[str, float]
    fallback_width: float
    wide_fallback_width: float


@dataclass
class RenderedCode:
    images: List[Image.Image]
    normalized_text: str
    text_tokens: int
    target_image_tokens: int
    per_image_tokens: List[int]
    actual_image_tokens: int
    token_ratio: float
    width: int
    height: int
    font_size: int
    page_count: int
    fill_rate: float
    python_indent_style: str


def text_token_count(text: str) -> int:
    if TIKTOKEN_AVAILABLE:
        encoding = _get_tiktoken_encoding("gpt-4")
        return max(1, len(encoding.encode(text)))
    return max(1, math.ceil(len(text) / 4))


@lru_cache(maxsize=8)
def _get_tiktoken_encoding(model_name: str):
    return tiktoken.encoding_for_model(model_name)


def image_token_count(width: int, height: int) -> int:
    return image_token_count_with_config(
        width,
        height,
        tile_size=DEFAULT_TILE_SIZE,
        tokens_per_tile=DEFAULT_TOKENS_PER_TILE,
    )


def image_token_count_with_config(
    width: int,
    height: int,
    tile_size: int,
    tokens_per_tile: int,
) -> int:
    return math.ceil(width / tile_size) * math.ceil(height / tile_size) * tokens_per_tile


def images_token_count(
    images: Sequence[Image.Image],
    tile_size: int = DEFAULT_TILE_SIZE,
    tokens_per_tile: int = DEFAULT_TOKENS_PER_TILE,
) -> int:
    return sum(
        image_token_count_with_config(
            image.width,
            image.height,
            tile_size=tile_size,
            tokens_per_tile=tokens_per_tile,
        )
        for image in images
    )


def normalize_code_tokens(
    code: str,
    language: str,
    python_indent_style: str = PYTHON_INDENT_STYLE,
    syntax_highlight: bool = True,
    theme: str = "modern",
    visible_newlines: bool = True,
) -> List[ColoredToken]:
    code = strip_leading_copyright(code)
    language = normalize_language(language)
    if language == "python":
        return _normalize_python_tokens(code, python_indent_style, syntax_highlight, theme, visible_newlines)
    return _normalize_general_tokens(code, language, syntax_highlight, theme, visible_newlines)


def normalize_code_text(
    code: str,
    language: str,
    python_indent_style: str = PYTHON_INDENT_STYLE,
) -> str:
    tokens = normalize_code_tokens(
        code,
        language=language,
        python_indent_style=python_indent_style,
        syntax_highlight=False,
        visible_newlines=True,
    )
    return "".join(text for text, _ in tokens)


def strip_leading_copyright(code: str) -> str:
    """Remove every line containing copyright markers."""
    return "".join(
        line
        for line in code.splitlines(keepends=True)
        if not is_copyright_line(line)
    )


def is_copyright_line(text: str) -> bool:
    lowered = text.lower()
    return "copyright" in lowered or "©" in text


def render_code(
    code: str,
    language: str,
    config: RenderConfig,
) -> RenderedCode:
    code = strip_leading_copyright(code)
    tokens = normalize_code_tokens(
        code,
        language=language,
        python_indent_style=config.python_indent_style,
        syntax_highlight=config.syntax_highlight,
        theme=config.theme,
        visible_newlines=config.visible_newlines,
    )
    return render_colored_tokens(tokens, code, config)


def render_code_segments(
    codes: Sequence[str],
    language: str,
    config: RenderConfig,
    separator_text: str = DEFAULT_SEGMENT_SEPARATOR,
) -> RenderedCode:
    tokens: List[ColoredToken] = []
    cleaned_codes = [strip_leading_copyright(code) for code in codes]
    for index, code in enumerate(cleaned_codes):
        if index:
            tokens.append(HARD_BREAK_TOKEN)
            tokens.append((separator_text, "#000000"))
            tokens.append(HARD_BREAK_TOKEN)
        tokens.extend(
            normalize_code_tokens(
                code,
                language=language,
                python_indent_style=config.python_indent_style,
                syntax_highlight=config.syntax_highlight,
                theme=config.theme,
                visible_newlines=config.visible_newlines,
            )
        )
    return render_colored_tokens(tokens, f"\n{separator_text}\n".join(cleaned_codes), config)


def render_colored_tokens(
    tokens: List[ColoredToken],
    source_text: str,
    config: RenderConfig,
) -> RenderedCode:
    if config.ratio < 1 or config.ratio > 8:
        raise ValueError("ratio must be in [1, 8]")
    if config.python_indent_style not in PYTHON_INDENT_STYLES:
        raise ValueError(f"python_indent_style must be one of {sorted(PYTHON_INDENT_STYLES)}")

    normalized_text = "".join(text for text, _ in tokens)
    text_tokens = text_token_count(source_text)
    target_image_tokens = max(config.tokens_per_tile, math.ceil(text_tokens / config.ratio))
    pieces = split_tokens(tokens)
    plan = choose_render_plan(pieces, target_image_tokens, config)
    images = draw_pages(pieces, plan, config)
    per_image_tokens = [
        image_token_count_with_config(
            image.width,
            image.height,
            tile_size=config.tile_size,
            tokens_per_tile=config.tokens_per_tile,
        )
        for image in images
    ]
    actual_image_tokens = sum(per_image_tokens)

    return RenderedCode(
        images=images,
        normalized_text=normalized_text,
        text_tokens=text_tokens,
        target_image_tokens=target_image_tokens,
        per_image_tokens=per_image_tokens,
        actual_image_tokens=actual_image_tokens,
        token_ratio=actual_image_tokens / text_tokens if text_tokens else 0.0,
        width=plan.width,
        height=plan.height,
        font_size=plan.font_size,
        page_count=len(images),
        fill_rate=plan.fill_rate,
        python_indent_style=config.python_indent_style,
    )


def choose_render_plan(
    pieces: List[ColoredToken],
    target_image_tokens: int,
    config: RenderConfig,
) -> RenderPlan:
    target_tiles = max(1, math.ceil(target_image_tokens / config.tokens_per_tile))
    max_width_tiles = max(1, config.max_resolution // config.tile_size)
    max_height_tiles = max(1, config.max_resolution // config.tile_size)
    max_page_tiles = max_width_tiles * max_height_tiles
    page_count = max(1, math.ceil(target_tiles / max_page_tiles))

    while True:
        per_page_tiles = max(1, math.ceil(target_tiles / page_count))
        width, height = choose_canvas_size(
            per_page_tiles * config.tokens_per_tile,
            tile_size=config.tile_size,
            tokens_per_tile=config.tokens_per_tile,
            aspect_ratio=config.aspect_ratio,
            min_resolution=config.min_resolution,
            max_resolution=config.max_resolution,
        )
        font_size, required_pages, fill_rate = choose_font_size_for_pages(
            pieces, width, height, page_count, config
        )
        if required_pages <= page_count:
            return tighten_render_plan(pieces, width, height, font_size, page_count, config)
        page_count = required_pages


def choose_canvas_size(
    target_image_tokens: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    tokens_per_tile: int = DEFAULT_TOKENS_PER_TILE,
    aspect_ratio: float = 1.6,
    min_resolution: int = 256,
    max_resolution: int = 4096,
) -> Tuple[int, int]:
    target_tiles = max(1, math.ceil(target_image_tokens / tokens_per_tile))
    min_width_tiles = max(1, math.ceil(min_resolution / tile_size))
    min_height_tiles = max(1, math.ceil(min_resolution / tile_size))
    max_width_tiles = max(1, max_resolution // tile_size)
    max_height_tiles = max(1, max_resolution // tile_size)
    min_page_tiles = min_width_tiles * min_height_tiles
    max_page_tiles = max_width_tiles * max_height_tiles
    target_tiles = min(max(target_tiles, min_page_tiles), max_page_tiles)
    max_tiles = min(max_page_tiles, max(target_tiles, math.ceil(target_tiles * 1.25)))
    best: Tuple[float, int, int] | None = None
    ideal_width = max(1, int(round(math.sqrt(target_tiles * aspect_ratio))))
    candidate_widths = set(range(min_width_tiles, min(max_width_tiles, 16) + 1))
    window = max(16, int(ideal_width * 0.35))
    candidate_widths.update(range(max(min_width_tiles, ideal_width - window), min(max_width_tiles, ideal_width + window) + 1))
    candidate_widths.update({ideal_width, ideal_width + 1, ideal_width + 2})

    for width_tiles in candidate_widths:
        if width_tiles < min_width_tiles or width_tiles > max_width_tiles:
            continue
        height_tiles = math.ceil(target_tiles / width_tiles)
        height_tiles = max(min_height_tiles, height_tiles)
        if height_tiles > max_height_tiles:
            continue
        tile_count = width_tiles * height_tiles
        if tile_count > max_tiles:
            continue
        aspect_diff = abs((width_tiles / height_tiles) - aspect_ratio)
        overhead = tile_count - target_tiles
        score = aspect_diff + (overhead / target_tiles) * 0.1
        if best is None or score < best[0]:
            best = (score, width_tiles, height_tiles)
    if best is None:
        width_tiles = min(max_width_tiles, max(min_width_tiles, ideal_width))
        height_tiles = min(max_height_tiles, max(min_height_tiles, math.ceil(target_tiles / width_tiles)))
        best = (0.0, width_tiles, height_tiles)
    _, width_tiles, height_tiles = best
    return width_tiles * tile_size, height_tiles * tile_size


def tighten_render_plan(
    pieces: List[ColoredToken],
    width: int,
    height: int,
    font_size: int,
    page_count: int,
    config: RenderConfig,
) -> RenderPlan:
    lines = layout_lines(pieces, width, font_size, config)
    pages = distribute_lines(lines, page_count)
    max_page_lines = max((len(page) for page in pages), default=1)
    line_height_px = max(1, int(font_size * config.line_height))
    required_height = max(1, max(0, config.margin_px) * 2 + max_page_lines * line_height_px)
    tightened_height = ceil_to_multiple(
        min(config.max_resolution, max(config.min_resolution, required_height)),
        config.tile_size,
    )
    tightened_height = min(config.max_resolution, max(config.tile_size, tightened_height))
    lines_per_page = max_lines_per_page(tightened_height, font_size, config)
    fill_rate = len(lines) / max(1, len(pages) * lines_per_page)
    return RenderPlan(width, tightened_height, font_size, len(pages), min(1.0, fill_rate))


def ceil_to_multiple(value: int, unit: int) -> int:
    return int(math.ceil(value / unit) * unit)


def choose_font_size_for_pages(
    pieces: List[ColoredToken],
    width: int,
    height: int,
    page_count: int,
    config: RenderConfig,
) -> Tuple[int, int, float]:
    low = config.min_font_size
    high = config.max_font_size
    best = low
    best_required_pages = 1
    best_fill_rate = 0.0
    while low <= high:
        mid = (low + high) // 2
        lines = layout_lines(pieces, width, mid, config)
        max_lines = max_lines_per_page(height, mid, config)
        required_pages = max(1, math.ceil(len(lines) / max_lines))
        fill_rate = len(lines) / max(1, page_count * max_lines)
        if required_pages <= page_count:
            best = mid
            best_required_pages = required_pages
            best_fill_rate = min(1.0, fill_rate)
            low = mid + 1
        else:
            high = mid - 1

    min_lines = layout_lines(pieces, width, config.min_font_size, config)
    min_required_pages = max(1, math.ceil(len(min_lines) / max_lines_per_page(height, config.min_font_size, config)))
    if min_required_pages > page_count:
        return config.min_font_size, min_required_pages, 1.0

    return best, best_required_pages, best_fill_rate


def draw_pages(
    pieces: List[ColoredToken],
    plan: RenderPlan,
    config: RenderConfig,
) -> List[Image.Image]:
    lines = layout_lines(pieces, plan.width, plan.font_size, config)
    pages = distribute_lines(lines, plan.page_count)
    font = get_font(plan.font_size)
    metrics = get_font_metrics(plan.font_size)
    line_height_px = max(1, int(plan.font_size * config.line_height))
    margin_px = max(0, config.margin_px)
    images: List[Image.Image] = []

    for page in pages:
        image = Image.new("RGB", (plan.width, plan.height), color=config.bg_color)
        draw = ImageDraw.Draw(image)
        y = margin_px
        for line in page:
            x = margin_px
            for text, color in line:
                draw.text((x, y), text, font=font, fill=color)
                x += measure_text_width(text, metrics)
            y += line_height_px
        images.append(image)

    return images or [Image.new("RGB", (plan.width, plan.height), color=config.bg_color)]


def distribute_lines(lines: List[List[ColoredToken]], page_count: int) -> List[List[List[ColoredToken]]]:
    if not lines:
        return [[]]
    page_count = max(1, min(page_count, len(lines)))
    pages: List[List[List[ColoredToken]]] = []
    start = 0
    for page_index in range(page_count):
        remaining_lines = len(lines) - start
        remaining_pages = page_count - page_index
        take = math.ceil(remaining_lines / remaining_pages)
        pages.append(lines[start:start + take])
        start += take
    return pages


def layout_lines(
    pieces: List[ColoredToken],
    width: int,
    font_size: int,
    config: RenderConfig,
) -> List[List[ColoredToken]]:
    metrics = get_font_metrics(font_size)
    margin_px = max(0, config.margin_px)
    available_width = max(1, width - 2 * margin_px)

    def measure(text: str) -> float:
        return measure_text_width(text, metrics)

    lines: List[List[ColoredToken]] = []
    line: List[ColoredToken] = []
    current_width = 0.0

    def finish_line(force: bool = False) -> None:
        nonlocal line, current_width
        if not line and not force:
            return
        lines.append(line)
        line = []
        current_width = 0.0

    def append_piece(text: str, color: str) -> None:
        nonlocal current_width
        if text.isspace():
            if not line:
                return
            text = " "
        piece_width = measure(text)
        if piece_width > available_width:
            for char in text:
                append_piece(char, color)
            return
        if line and current_width + piece_width > available_width:
            finish_line()
            if text.isspace():
                return
        line.append((text, color))
        current_width += piece_width

    for text, color in pieces:
        if (text, color) == HARD_BREAK_TOKEN:
            finish_line(force=True)
            continue
        append_piece(text, color)
    finish_line()
    return lines


def max_lines_per_page(height: int, font_size: int, config: RenderConfig) -> int:
    margin_px = max(0, config.margin_px)
    available_height = max(1, height - 2 * margin_px)
    line_height_px = max(1, int(font_size * config.line_height))
    return max(1, available_height // line_height_px)


def split_tokens(tokens: Iterable[ColoredToken]) -> List[ColoredToken]:
    pieces: List[ColoredToken] = []
    for text, color in tokens:
        if (text, color) == HARD_BREAK_TOKEN:
            pieces.append(HARD_BREAK_TOKEN)
            continue
        for part in re.findall(r"\s+|\S+", text):
            pieces.append((part, color))
    return pieces


def save_rendered(rendered: RenderedCode, output_dir: Path, stem: str) -> List[str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, image in enumerate(rendered.images, start=1):
        expected_tokens = rendered.per_image_tokens[index - 1]
        path = output_dir / f"{stem}_page_{index:04d}_{expected_tokens}.png"
        image.save(path)
        paths.append(str(path))
    return paths


@lru_cache(maxsize=128)
def get_font_metrics(font_size: int) -> FontMetrics:
    font = get_font(font_size)
    scratch = Image.new("RGB", (1, 1))
    draw = ImageDraw.Draw(scratch)
    char_widths = {char: draw.textlength(char, font=font) for char in METRIC_CHARS}
    fallback_width = char_widths.get("x") or draw.textlength("x", font=font)
    wide_fallback_width = draw.textlength("汉", font=font)
    return FontMetrics(font_size, char_widths, fallback_width, wide_fallback_width)


def measure_text_width(text: str, metrics: FontMetrics) -> float:
    total = 0.0
    for char in text:
        width = metrics.char_widths.get(char)
        if width is not None:
            total += width
        elif unicodedata.east_asian_width(char) in {"F", "W"}:
            total += metrics.wide_fallback_width
        else:
            total += metrics.fallback_width
    return total


def normalize_language(language: str) -> str:
    value = (language or "python").lower()
    if value in {"py", "python3"}:
        return "python"
    if value in {"js", "ts", "javascript", "typescript"}:
        return "javascript"
    return value


def _normalize_python_tokens(
    code: str,
    python_indent_style: str,
    syntax_highlight: bool,
    theme: str,
    visible_newlines: bool,
) -> List[ColoredToken]:
    lines = code.replace("\t", "    ").splitlines()
    indent_stack = [0]
    output: List[ColoredToken] = []
    pending_block = False

    for line_index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            if visible_newlines and line_index < len(lines) - 1:
                output.extend(_visible_newline_tokens(has_content=False))
            continue

        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if python_indent_style != "none":
            while len(indent_stack) > 1 and indent < indent_stack[-1]:
                indent_stack.pop()
                output.extend(_dedent_tokens(1, python_indent_style))
            if pending_block and indent > indent_stack[-1]:
                indent_stack.append(indent)
                output.extend(_indent_tokens(1, python_indent_style))
        pending_block = False

        output.extend(colorize_fragment(stripped, "python", syntax_highlight, theme))
        if visible_newlines and line_index < len(lines) - 1:
            output.extend(_visible_newline_tokens(has_content=True))
        else:
            output.append((" ", "#000000"))
        pending_block = stripped.endswith(":")

    if python_indent_style != "none":
        while len(indent_stack) > 1:
            indent_stack.pop()
            output.extend(_dedent_tokens(1, python_indent_style))

    return output


def _normalize_general_tokens(
    code: str,
    language: str,
    syntax_highlight: bool,
    theme: str,
    visible_newlines: bool,
) -> List[ColoredToken]:
    output: List[ColoredToken] = []
    lines = code.replace("\t", "    ").splitlines()
    for line_index, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            if visible_newlines and line_index < len(lines) - 1:
                output.extend(_visible_newline_tokens(has_content=False))
            continue
        output.extend(colorize_fragment(stripped, language, syntax_highlight, theme))
        if visible_newlines and line_index < len(lines) - 1:
            output.extend(_visible_newline_tokens(has_content=True))
        else:
            output.append((" ", "#000000"))
    return output


def _visible_newline_tokens(has_content: bool) -> List[ColoredToken]:
    prefix = " " if has_content else ""
    return [(f"{prefix}{VISIBLE_NEWLINE_TOKEN} ", "#000000")]


def _indent_tokens(count: int, python_indent_style: str) -> List[ColoredToken]:
    if python_indent_style == "braces":
        return [("{ ", "#000000")] * count
    return [(f"{INDENT_TOKEN} ", "#000000")] * count


def _dedent_tokens(count: int, python_indent_style: str) -> List[ColoredToken]:
    if python_indent_style == "braces":
        return [("} ", "#000000")] * count
    return [(f"{DEDENT_TOKEN} ", "#000000")] * count


def colorize_fragment(
    text: str,
    language: str,
    syntax_highlight: bool,
    theme: str,
) -> List[ColoredToken]:
    if not syntax_highlight or not PYGMENTS_AVAILABLE:
        return [(text, "#000000")]
    try:
        lexer = _get_lexer(language)
        theme_items = _get_theme_items(theme)
        result = []
        for token_type, fragment in lex(text, lexer):
            fragment = fragment.replace("\n", " ")
            if fragment:
                result.append((fragment, _color_for_token(token_type, theme_items)))
        return result
    except Exception:
        return [(text, "#000000")]


@lru_cache(maxsize=16)
def _get_lexer(language: str):
    return get_lexer_by_name(language)


@lru_cache(maxsize=8)
def _get_theme_items(theme: str) -> Tuple[Tuple[str, str], ...]:
    theme_map = MODERN_THEME if theme == "modern" else LIGHT_THEME
    return tuple(theme_map.items())


def _color_for_token(token_type, theme_items: Tuple[Tuple[str, str], ...]) -> str:
    token_name = str(token_type)
    for name, color in theme_items:
        if name in token_name:
            return color
    return "#000000"


@lru_cache(maxsize=64)
def get_font(font_size: int):
    font_paths = [
        "/System/Library/Fonts/Menlo.ttc",
        "/Library/Fonts/Courier New.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for path in font_paths:
        if Path(path).exists():
            return ImageFont.truetype(path, font_size)
    return ImageFont.load_default()

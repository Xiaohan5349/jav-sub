"""Static frontend ES module import/export, HTML ID wiring, and WCAG AA contrast contract."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core.events import compute_overall_percent

REPO_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = REPO_ROOT / "src" / "web" / "static"
JS_DIR = STATIC_DIR / "js"


def _srgb_channel(c: int) -> float:
    v = c / 255.0
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def _luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return 0.2126 * _srgb_channel(r) + 0.7152 * _srgb_channel(g) + 0.0722 * _srgb_channel(b)


def _contrast_ratio(fg: str, bg: str) -> float:
    l1, l2 = _luminance(fg), _luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


@pytest.mark.parametrize(("folder", "count"), [(STATIC_DIR, 10), (STATIC_DIR / "v1", 6)])
def test_every_js_import_resolves_to_an_existing_module_and_export(folder: Path, count: int) -> None:
    export_re = re.compile(r"export\s+(?:async\s+)?(?:function|const|let|class)\s+([A-Za-z0-9_$]+)")
    import_re = re.compile(r"import\s*\{([^}]+)\}\s*from\s*['\"](\./[^'\"]+)['\"]")

    exports_by_file: dict[Path, set[str]] = {}
    js_files = sorted((folder / "js").glob("*.js"))
    assert len(js_files) == count

    for jf in js_files:
        text = jf.read_text(encoding="utf-8")
        exports_by_file[jf.resolve()] = set(export_re.findall(text))
        # Ensure zero blocking window.alert() calls in frontend code.
        assert "alert(" not in text, f"Blocking alert() found in {jf.name}"

    for jf in js_files:
        text = jf.read_text(encoding="utf-8")
        for match in import_re.finditer(text):
            names = [n.strip().split(" as ")[0].strip() for n in match.group(1).split(",") if n.strip()]
            target = (jf.parent / match.group(2)).resolve()
            assert target in exports_by_file, f"{jf.name} imports missing file {match.group(2)}"
            for sym in names:
                assert sym in exports_by_file[target], f"{jf.name} imports missing export {sym} from {target.name}"


@pytest.mark.parametrize("folder", [STATIC_DIR, STATIC_DIR / "v1"])
def test_every_byId_lookup_in_js_exists_in_index_html_and_no_emojis(folder: Path) -> None:
    html = (folder / "index.html").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    byid_re = re.compile(r"byId\(\s*['\"]([^'\"]+)['\"]\s*\)")

    for jf in (folder / "js").glob("*.js"):
        text = jf.read_text(encoding="utf-8")
        for ref_id in byid_re.findall(text):
            assert ref_id in html_ids, f"{jf.name} references #${ref_id} which is missing in index.html"

    for banned_emoji in ("📁", "🎯", "🌐", "🔑", "📭", "👁", "🙈"):
        assert banned_emoji not in html


def _over(behind: int, tone: list[int], share: float) -> str:
    """The colour of glass with this tone in front of black (0) or white (255)."""
    return "#" + "".join(f"{round(c * share + behind * (1 - share)):02x}" for c in tone)


def test_css_theme_tokens_meet_wcag_aa_contrast_and_cover_required_states() -> None:
    css = (STATIC_DIR / "style.css").read_text(encoding="utf-8")
    light, dark = (
        dict(re.findall(r"--([a-z0-9-]+)\s*:\s*([^;]+);", css[css.index(theme) :].split("}", 1)[0]))
        for theme in (":root {", '[data-theme="dark"] {')
    )
    dark = {**light, **dark}
    for tokens, worst in ((light, 0), (dark, 255)):
        tone = [int(v) for v in tokens["tone"].split()]
        # Panels get their tint from the picture (scene.js). Dialogs have to be legible in front of anything.
        dialog = _over(worst, tone, float(tokens["ad"]))
        for ink, least in (("fg", 7.0), ("fg2", 4.5), ("bad-t", 4.5), ("warn-t", 4.5), ("ok-t", 4.5)):
            assert _contrast_ratio(tokens[ink], dialog) >= least, ink
        for fill in ("act", "act2"):
            assert _contrast_ratio(tokens["on-act"], tokens[fill]) >= 4.5, fill
        for fill in ("audio", "ja", "cut", "zh", "file", "go", "red"):
            assert _contrast_ratio(tokens["ink"], tokens[fill]) >= 4.5, fill
    rules = css.split("}", 2)[2]
    assert not re.findall(r"#[0-9a-fA-F]{3,8}\b(?=[^{}]*;)", rules), "colours are defined in the tokens"

    for required_selector in (".drop.picking", ".log-line.warn", ".log-line.stage-error"):
        assert required_selector in css, f"Missing required CSS selector: {required_selector}"


def test_stage_bars_end_where_the_backend_says() -> None:
    js = (JS_DIR / "jobs.js").read_text(encoding="utf-8")
    ends = {
        kind: [None if end.strip() == "null" else float(end) for end in values.split(",")]
        for kind, values in re.findall(r"^  (full|ja_only|text_only): \[([^\]]+)\]", js, re.M)
    }
    starts = ("probing", "asr_transcribing", "planning_cues", "translating", "exporting")
    for kind, options in {
        "full": {},
        "ja_only": {"skip_translation": True},
        "text_only": {"skip_asr": True},
    }.items():
        shown = [stage for stage, end in zip(starts, ends[kind], strict=True) if end is not None]
        reached = [end for end in ends[kind] if end is not None]
        assert [compute_overall_percent(stage, **options) for stage in shown[1:]] == reached[:-1], kind
        assert reached[-1] == 100

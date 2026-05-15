"""Phase E4-E6: markdown + math + diff + scorecard.

Static checks on the frontend bundle + a python-side schema check that
BankEntry now accepts the `latex` flag.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parent.parent / "web" / "static"
HTML = (WEB / "index.html").read_text(encoding="utf-8")
CSS  = (WEB / "styles.css").read_text(encoding="utf-8")
JS   = (WEB / "app.js").read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# E4: vendor libraries loaded (markdown + math + code + chart + diff)
# ----------------------------------------------------------------------
@pytest.mark.parametrize("lib,url_fragment", [
    ("marked",            "marked@13"),
    ("DOMPurify",         "dompurify@3"),
    ("KaTeX",             "katex@0.16.11/dist/katex.min.js"),
    ("KaTeX auto-render", "katex@0.16.11/dist/contrib/auto-render.min.js"),
    ("highlight.js core", "highlight.min.js"),
    ("highlight.js python", "languages/python.min.js"),
    ("Chart.js",          "chart.js@4"),
    ("diff-match-patch",  "diff-match-patch@1"),
])
def test_vendor_library_loaded(lib: str, url_fragment: str):
    assert url_fragment in HTML, f"{lib}: {url_fragment} not loaded"


def test_katex_css_is_loaded():
    assert "katex@0.16.11/dist/katex.min.css" in HTML
    # SRI hash pinned so a CDN compromise can't swap the file. Search
    # within ~500 chars on either side of the CSS reference.
    idx = HTML.find("katex.min.css")
    window = HTML[max(0, idx - 500):idx + 500]
    assert "integrity=" in window, "KaTeX CSS loaded without SRI integrity hash"


def test_only_jsdelivr_is_used_as_third_party_origin():
    """CSP allowlists exactly one third-party CDN — verify nothing sneaks in."""
    sources = re.findall(r'<(?:script|link)[^>]+(?:src|href)="(https?://[^"]+)"', HTML)
    bad = [u for u in sources if "cdn.jsdelivr.net" not in u]
    assert not bad, f"non-jsdelivr origins in HTML: {bad}"


# ----------------------------------------------------------------------
# E4: markdown + math + code rendering pipeline
# ----------------------------------------------------------------------
def test_app_uses_marked_then_dompurify_then_katex_then_hljs():
    """The order matters: parse markdown -> sanitise -> KaTeX -> hljs."""
    fn = JS[JS.find("function renderMarkdownSafe"):JS.find("function renderMathIn")]
    # All four steps present, in order.
    assert "marked.parse" in fn
    assert "DOMPurify.sanitize" in fn
    assert "renderMathIn" in fn
    assert "renderCodeIn" in fn
    idx_marked = fn.find("marked.parse")
    idx_purify = fn.find("DOMPurify.sanitize")
    idx_math   = fn.find("renderMathIn")
    idx_code   = fn.find("renderCodeIn")
    assert idx_marked < idx_purify < idx_math < idx_code, (
        f"render order wrong: marked={idx_marked} purify={idx_purify} "
        f"math={idx_math} code={idx_code}"
    )


def test_katex_delimiters_match_brief():
    """Inline $...$ and display $$...$$ both supported (per brief)."""
    assert re.search(r'left:\s*"\$\$".+right:\s*"\$\$".+display:\s*true', JS,
                     flags=re.DOTALL)
    assert re.search(r'left:\s*"\$".+right:\s*"\$".+display:\s*false', JS,
                     flags=re.DOTALL)


def test_app_runs_hljs_on_programming_code_blocks():
    """Code blocks in PROGRAMMING questions get python syntax highlight."""
    assert "language-python" in JS
    assert "hljs.highlightElement" in JS


def test_app_renders_math_in_question_prompts_when_latex_flag_set():
    """Per-bank-entry latex flag: when true, the prompt gets KaTeX too."""
    # Look for the conditional `if (q.latex)` around the prompt render.
    assert re.search(r"if\s*\(\s*q\.latex\s*\)", JS)


# ----------------------------------------------------------------------
# E4: BankEntry now accepts `latex: bool`
# ----------------------------------------------------------------------
def test_bank_entry_accepts_latex_flag():
    from src.config import BankEntry, validate_bank
    entry = BankEntry(
        id="T1-Q1", topic_id=1, topic_name="T1",
        priority="high", question="What is $\\sigma(x)$?",
        canonical_answer="The sigmoid: $1/(1+e^{-x})$",
        latex=True,
    )
    assert entry.latex is True


def test_bank_entry_latex_defaults_to_false():
    from src.config import BankEntry
    entry = BankEntry(
        id="T1-Q1", topic_id=1, topic_name="T1",
        priority="high", question="x",
    )
    assert entry.latex is False


def test_validate_bank_accepts_latex_field():
    from src.config import validate_bank
    entries = validate_bank([{
        "id": "T1-Q1", "topic_id": 1, "topic_name": "T1",
        "priority": "high", "question": "Compute $$\\text{softmax}(x)$$",
        "latex": True,
    }])
    assert entries[0]["latex"] is True


# ----------------------------------------------------------------------
# E5: feedback affordances — score animation, diff view, distractor inline,
#     "Why am I seeing this?"
# ----------------------------------------------------------------------
def test_score_chip_animates_from_zero():
    assert "animateScoreChip" in JS
    assert "requestAnimationFrame" in JS
    # Starts the display at 0/max and tweens to target.
    assert re.search(r"chip\.textContent\s*=\s*`0/\$\{max\}`", JS)


def test_diff_view_uses_diff_match_patch():
    assert "diff_match_patch" in JS
    assert "diff_cleanupSemantic" in JS
    # Three diff classes the CSS knows about.
    for cls in ("diff-eq", "diff-add", "diff-del"):
        assert cls in JS, f"{cls!r} not used in renderTextDiff"
        assert cls in CSS, f"{cls!r} not styled in styles.css"


def test_diff_view_invoked_for_short_wrong_answers():
    """The brief specifies the diff appears under SHORT answers after reveal."""
    snippet = JS[JS.find("async function revealCurrent"):
                 JS.find("function getStudentAnswer")]
    assert 'q.section === "SHORT"' in snippet
    assert "renderTextDiff" in snippet


def test_distractor_reason_appears_inline_under_wrong_option():
    """E5: distractor_reason shown under the wrong option the user picked,
    italic muted text."""
    assert "decorateMcqAfterSubmit" in JS
    assert "option-correct" in JS and "option-wrong" in JS
    assert "distractor-reason" in JS
    # And the CSS gives it the italic + muted look.
    assert re.search(r"\.distractor-reason\s*{[^}]*font-style:\s*italic", CSS,
                     flags=re.DOTALL)


def test_correct_option_gets_checkmark_via_css():
    assert re.search(r"\.option-correct::after\s*{[^}]*content:\s*\"✓\"",
                     CSS, flags=re.DOTALL)


def test_why_am_i_seeing_this_expander_present():
    # JS constructs the expander with `className = "why-expander"`; CSS
    # styles it under `.why-expander`. Both should be present.
    assert 'why-expander' in JS
    assert '.why-expander' in CSS
    assert "Why am I seeing this?" in JS
    # Surfaces topic / seed / mode at minimum.
    assert "topic_id" in JS and "source_seed_id" in JS and "generation_mode" in JS


# ----------------------------------------------------------------------
# E6: scorecard with bar chart + heatmap + print + practice-wrong
# ----------------------------------------------------------------------
def test_scorecard_region_present_in_html():
    assert 'id="scorecard"' in HTML
    assert 'id="scorecard-bar"' in HTML
    assert 'id="topic-heatmap"' in HTML
    assert 'id="print-btn"' in HTML
    assert 'id="practice-wrong-btn"' in HTML


def test_scorecard_uses_chartjs():
    assert "new Chart(" in JS
    # Stacked bar layout — score + remaining-possible stack.
    assert re.search(r"stacked:\s*true", JS)


def test_topic_heatmap_renders_one_cell_per_topic():
    snippet = JS[JS.find("function renderScorecard"):
                 JS.find("Practice-wrong-topics")]
    assert "topic-heatmap" in snippet
    assert "cell.textContent" in snippet
    # Hover text shows raw counts.
    assert "title =" in snippet


def test_export_to_pdf_via_window_print():
    """Phase E6 brief: avoid the jspdf dep, use window.print() + print stylesheet."""
    assert "window.print()" in JS


def test_print_stylesheet_hides_chrome():
    """When printing, header/palette/actions should disappear so the
    PDF is just questions + scorecard."""
    assert "@media print" in CSS
    media_print = CSS[CSS.find("@media print"):]
    for cls in (".app-header", ".palette", ".help-button", ".actions"):
        assert cls in media_print, f"{cls!r} not hidden in print stylesheet"


def test_practice_wrong_topics_button_collects_weak_topics():
    """The button rebuilds the paper on a topic where score < 50%."""
    handler = JS[JS.find("practice-wrong-btn"):]
    assert "byTopic" in handler
    assert "< 0.5" in handler or "(g.score / q.marks)" in handler


def test_scorecard_renders_after_every_question_answered():
    """maybeRenderScorecard is called from submitCurrent + autoEndExam."""
    submit_block = JS[JS.find("async function submitCurrent"):
                      JS.find("async function revealCurrent")]
    assert "maybeRenderScorecard" in submit_block

    auto_block = JS[JS.find("function autoEndExam"):
                    JS.find("function toast")]
    assert "maybeRenderScorecard" in auto_block

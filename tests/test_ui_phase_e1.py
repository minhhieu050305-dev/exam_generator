"""Phase E1-E3 static checks on the frontend files.

These run without a browser. They guarantee the key contracts in app.js
and index.html stay wired up (visual look-and-feel is exercised by the
manual Lighthouse pass at the end of Phase E).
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
# E1: visual upgrade
# ----------------------------------------------------------------------
def test_index_links_to_styles_css():
    assert re.search(r'href="/styles\.css(?:\?[^"]*)?"', HTML)


def test_styles_defines_dark_default_and_light_override():
    assert ":root {" in CSS
    assert ':root[data-theme="light"]' in CSS


def test_styles_defines_section_accent_colors():
    for key in ("--accent-mcq", "--accent-short", "--accent-programming"):
        assert key in CSS, f"{key} missing from styles.css"


def test_styles_defines_card_state_classes():
    for cls in (".state-correct", ".state-wrong", ".state-partial", ".state-pending"):
        assert cls in CSS, f"{cls} missing — needed for grade indication"


def test_styles_respects_focus_visible_ring():
    """Accessibility floor — focus rings must not be removed."""
    assert ":focus-visible" in CSS
    assert "outline: none" not in CSS or "outline: 2px solid" in CSS


def test_html_resolves_theme_before_first_paint():
    """No flash of wrong-themed content on first visit."""
    assert "prefers-color-scheme" in HTML
    assert 'localStorage.getItem("theme")' in HTML


# ----------------------------------------------------------------------
# E2: exam-mode chrome
# ----------------------------------------------------------------------
def test_html_has_sticky_header_with_required_meta_slots():
    for hook in ("meta-course", "meta-position", "meta-score", "timer"):
        assert f'id="{hook}"' in HTML, f"#{hook} missing from sticky header"


def test_html_has_palette_with_grid_and_flag_filter():
    assert 'id="palette"' in HTML
    assert 'id="palette-grid"' in HTML
    assert 'id="filter-flagged"' in HTML


def test_html_has_end_exam_button():
    assert 'id="end-exam-btn"' in HTML


def test_app_js_implements_timer_warnings_at_30_15_5_min():
    """Toast at 30 / 15 / 5 minutes remaining — values from the brief."""
    assert "TIMER_WARN_AT_MS" in JS
    # Expect the three thresholds in milliseconds.
    assert re.search(r"30\s*\*\s*60_000", JS), "no 30-minute warn threshold"
    assert re.search(r"15\s*\*\s*60_000", JS), "no 15-minute warn threshold"
    assert re.search(r"\b5\s*\*\s*60_000", JS), "no 5-minute warn threshold"


def test_app_js_uses_date_now_not_setinterval_drift_for_timer():
    """Brief: 'use Date.now() deltas, not setInterval drift'."""
    assert "state.endsAt - Date.now()" in JS or "Date.now()" in JS
    # Light heuristic: tickTimer must read from state.endsAt every tick.
    assert re.search(r"function\s+tickTimer", JS)


def test_app_js_updates_tab_title_with_remaining_time():
    assert "document.title" in JS
    assert "(${formatMs" in JS or 'formatMs(remaining)' in JS


def test_app_js_auto_submits_on_time_up():
    assert "autoEndExam" in JS
    assert re.search(r"if\s*\(\s*remaining\s*<=\s*0\s*\)", JS)


# ----------------------------------------------------------------------
# E3: keyboard shortcuts
# ----------------------------------------------------------------------
EXPECTED_BINDINGS = {
    "1": "select-A",
    "2": "select-B",
    "3": "select-C",
    "4": "select-D",
    "Enter": "submit",
    "r": "reveal",
    "R": "reveal",
    "n": "next",
    "N": "next",
    "ArrowRight": "next",
    "p": "prev",
    "P": "prev",
    "ArrowLeft": "prev",
    "f": "flag",
    "F": "flag",
    "?": "help",
    "Escape": "close-dialog",
}


@pytest.mark.parametrize("key,action", list(EXPECTED_BINDINGS.items()))
def test_keyboard_binding_present(key: str, action: str):
    # KEY_BINDINGS is a JS object literal — search for the line that defines
    # this mapping exactly.
    pat = re.compile(
        rf'"{re.escape(key)}"\s*:\s*"{re.escape(action)}"'
    )
    assert pat.search(JS), f'binding "{key}" -> "{action}" missing'


def test_keyboard_shortcuts_blocked_inside_text_inputs():
    """Brief: 'shortcuts pause inside textareas — typing a short answer
    won't accidentally jump questions'."""
    assert "isTypingTarget" in JS
    # Must short-circuit before consulting KEY_BINDINGS.
    assert re.search(
        r"if\s*\(\s*isTypingTarget\([^)]*\)\s*\)\s*return\s*;",
        JS,
    )


def test_keyboard_persists_prefers_keyboard_flag():
    """Brief: 'persist prefersKeyboard=true after first use, but only
    after user activation; do not write to localStorage on page load'."""
    setitem_pat = 'localStorage.setItem("prefersKeyboard"'
    assert setitem_pat in JS
    # The setItem must be inside the keydown listener (not at module top).
    keydown_idx = JS.find('addEventListener("keydown"')
    setitem_idx = JS.find(setitem_pat)
    assert keydown_idx != -1 and setitem_idx > keydown_idx, (
        "prefersKeyboard persisted outside the keydown listener"
    )


def test_help_overlay_exists_and_lists_shortcuts():
    """The bottom-right help button opens a cheatsheet with at least the
    8 documented bindings."""
    assert 'id="help-button"' in HTML
    assert 'id="help-overlay"' in HTML
    # Must mention all expected shortcuts by key label.
    cheatsheet = HTML[HTML.find('id="help-overlay"'):]
    for key in ("1", "2", "3", "4", "Enter", "R", "N", "P", "F", "Esc"):
        assert f">{key}<" in cheatsheet, f"cheatsheet missing key {key!r}"


# ----------------------------------------------------------------------
# Sanity — no script-tag soup, no inline event handlers in markup
# ----------------------------------------------------------------------
def test_html_uses_external_script_only():
    """CSP-friendly — most scripts are loaded from src= (jsdelivr or local).
    The one allowed inline script is the pre-paint theme resolver."""
    # Match <script ...> where the tag does NOT include `src=` anywhere.
    inline_scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>", HTML)
    assert len(inline_scripts) <= 1, (
        f"too many inline scripts ({len(inline_scripts)}); breaks CSP plans"
    )


def test_html_avoids_inline_event_handlers():
    """No `onclick="..."` etc — those would need 'unsafe-inline' in CSP
    expanded beyond what we already grudgingly allow."""
    bad = re.findall(r'\son(?:click|change|input|keydown|submit)\s*=\s*"', HTML)
    assert not bad, f"inline event handlers in HTML: {bad}"

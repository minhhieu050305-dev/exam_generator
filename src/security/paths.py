"""Path resolution that refuses to follow `..` or absolute paths out of
allowed bases. Used by the web layer where the course name comes from an
HTTP request.

CLI consumers stay with `Course.load(path)` — there the user is local
and we trust them with arbitrary paths.
"""
from __future__ import annotations

import re
from pathlib import Path

# Bases that the web layer is willing to mount courses from. Relative to
# project root. Order matters: first match wins.
ALLOWED_BASES: tuple[str, ...] = ("examples", "user_data")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def resolve_course(name: str, *,
                   project_root: Path | None = None,
                   allowed_bases: tuple[str, ...] = ALLOWED_BASES) -> Path:
    """Map a user-supplied course string onto a safe on-disk path.

    Accepted shapes (all resolved relative to project_root):

        "demo"                  -> examples/demo                  (auto-discover)
        "my-course"             -> user_data/my-course
        "examples/demo"         -> examples/demo                  (explicit base)
        "user_data/imported-course" -> user_data/imported-course

    Rejected (raise ValueError):

        "../../etc/passwd"      escapes the allowed bases
        "/etc/passwd"           absolute path
        "user_data/../../foo"   resolves outside user_data/
        "C:\\Windows\\System32"  absolute
        "examples/demo/.."       resolves to the project root

    Side effect: also requires the resolved directory to contain
    exam_config.yaml — otherwise FileNotFoundError.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"course name must be a non-empty string, got {name!r}")
    root = (project_root or PROJECT_ROOT).resolve()

    # Reject obvious absolute paths up front for a friendly error before
    # the resolve() call (which would also catch it). Check both Path's
    # is_absolute (platform-aware) AND string prefixes ('/', '\\', drive
    # letter) because on Windows `Path('/etc/passwd').is_absolute()` is
    # False (no drive) but we still want to reject it.
    if (
        name.startswith("/")
        or name.startswith("\\")
        or re.match(r"^[A-Za-z]:[\\/]", name)
    ):
        raise ValueError(f"absolute course path not allowed: {name!r}")
    raw = Path(name)
    if raw.is_absolute():
        raise ValueError(f"absolute course path not allowed: {name!r}")

    # Resolve candidates in order. The first base whose join() lands the
    # target inside the base wins.
    explicit_base = None
    for base_name in allowed_bases:
        try:
            if raw.parts and raw.parts[0] == base_name:
                explicit_base = base_name
                break
        except IndexError:
            continue

    if explicit_base is not None:
        base = (root / explicit_base).resolve()
        candidate = (root / raw).resolve()
    else:
        # Implicit base — try each.
        for base_name in allowed_bases:
            base = (root / base_name).resolve()
            candidate = (base / raw).resolve()
            if _is_within(candidate, base) and candidate.is_dir():
                break
        else:
            # Nothing matched — default to the first base for the error message.
            base = (root / allowed_bases[0]).resolve()
            candidate = (base / raw).resolve()

    if not _is_within(candidate, base):
        raise ValueError(
            f"course path {name!r} escapes {base.relative_to(root)}/"
        )
    if not candidate.is_dir():
        raise FileNotFoundError(f"course directory not found: {candidate}")
    cfg = candidate / "exam_config.yaml"
    if not cfg.is_file():
        raise FileNotFoundError(f"no exam_config.yaml in {candidate}")
    return candidate


def _is_within(path: Path, base: Path) -> bool:
    """Cross-platform `path.is_relative_to(base)` with symlink awareness."""
    try:
        path.resolve().relative_to(base.resolve())
    except ValueError:
        return False
    return True

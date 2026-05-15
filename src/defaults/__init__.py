"""Default configuration templates.

These are loaded by the materialiser when the user uploads content
(PDF / Word / question_bank) without an explicit exam_config.yaml.

Templates live as YAML files in this directory so the format is data, not
Python literals — anyone can tweak the default DL exam shape by editing
`exam_config_deep_learning.yaml` without touching code.
"""
from pathlib import Path

import yaml

DEFAULTS_DIR = Path(__file__).resolve().parent


def load_default_exam_config(template: str = "deep_learning") -> dict:
    """Return the named default exam_config as a dict.

    Args:
        template: stem of the YAML file in this directory. Default
            'deep_learning' loads exam_config_deep_learning.yaml.

    Returns:
        Plain dict. The caller is expected to overlay course_name +
        topics + (optionally) section counts and then pass through
        ExamConfig(**data) for validation.
    """
    path = DEFAULTS_DIR / f"exam_config_{template}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"Default exam config template not found: {path.name}")
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


__all__ = ["load_default_exam_config", "DEFAULTS_DIR"]

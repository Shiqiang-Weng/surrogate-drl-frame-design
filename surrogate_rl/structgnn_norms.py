from __future__ import annotations

import ast
from typing import Dict


def parse_norm_dict(log_text: str) -> Dict[str, object]:
    lines = log_text.splitlines()
    for index, line in enumerate(lines):
        if line.strip().startswith("Normalization dictionary"):
            for follow in lines[index + 1 :]:
                stripped = follow.strip()
                if stripped.startswith("{") and stripped.endswith("}"):
                    return ast.literal_eval(stripped)
    raise ValueError("Normalization dictionary was not found in the training log.")


__all__ = ["parse_norm_dict"]

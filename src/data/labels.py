"""Canonical label space for the rock subgenre task.

The label set was frozen after the Stage 1 FMA metadata audit (see
`reports/data_audit.md`).  Three genres from the original proposal -- grunge,
math rock, and emo -- do not exist anywhere in FMA's 163-genre taxonomy, so they
were dropped instead of being mapped onto a similar-sounding genre.

This module is deliberately dependency-free so that label encoding can be
imported and tested before the heavy ML stack is installed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

# Order defines the column order of every label matrix in the project.
LABELS: tuple[str, ...] = (
    "punk_rock",
    "post_punk",
    "shoegaze",
    "post_rock",
    "progressive_rock",
    "noise_rock",
    "psychedelic_rock",
    "indie_rock",
)

# Human-readable names used in reports and figures.
DISPLAY_NAMES: dict[str, str] = {
    "punk_rock": "Punk Rock",
    "post_punk": "Post-Punk",
    "shoegaze": "Shoegaze",
    "post_rock": "Post-Rock",
    "progressive_rock": "Progressive Rock",
    "noise_rock": "Noise Rock",
    "psychedelic_rock": "Psychedelic Rock",
    "indie_rock": "Indie Rock",
}

# FMA genre ids (data/metadata/fma_metadata/genres.csv).
FMA_GENRE_IDS: dict[str, int] = {
    "punk_rock": 25,
    "post_punk": 89,
    "shoegaze": 359,
    "post_rock": 26,
    "progressive_rock": 98,
    "noise_rock": 53,
    "psychedelic_rock": 58,
    "indie_rock": 66,
}

LABEL_TO_FMA_ID: dict[str, int] = FMA_GENRE_IDS
FMA_ID_TO_LABEL: dict[int, str] = {gid: label for label, gid in FMA_GENRE_IDS.items()}

# Genres from the proposal that could not be represented with FMA data.
DROPPED_LABELS: dict[str, str] = {
    "grunge": "no FMA genre id; absent from the 163-genre taxonomy",
    "math_rock": "no FMA genre id; absent from the 163-genre taxonomy",
    "emo": "no FMA genre id; absent from the 163-genre taxonomy",
}


def encode(fma_genre_ids: Iterable[int]) -> list[int]:
    """Map an iterable of FMA genre ids to a 0/1 multi-label vector.

    Genre ids that are not part of the final label set are ignored.  The result
    is ordered exactly like :data:`LABELS`.
    """
    present = {int(gid) for gid in fma_genre_ids}
    return [1 if FMA_GENRE_IDS[label] in present else 0 for label in LABELS]


def decode(vector: Sequence[int | float], threshold: float = 0.5) -> list[str]:
    """Map a probability or 0/1 vector back to the list of label names."""
    if len(vector) != len(LABELS):
        raise ValueError(f"expected {len(LABELS)} values, got {len(vector)}")
    return [label for label, value in zip(LABELS, vector) if value >= threshold]


def label_names_from_ids(fma_genre_ids: Iterable[int]) -> list[str]:
    """Human-readable labels that co-occur in one track's FMA genre list."""
    present = {int(gid) for gid in fma_genre_ids}
    return [label for label in LABELS if FMA_GENRE_IDS[label] in present]


def check_label_config(names: Sequence[str]) -> None:
    """Fail loudly if a config file disagrees with this module's label order."""
    if tuple(names) != LABELS:
        raise ValueError(f"config labels {list(names)} != canonical {list(LABELS)}")


def save_label_spec(path: Path) -> None:
    """Persist the label order + mapping so trained artifacts stay interpretable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "labels": list(LABELS),
                "display_names": DISPLAY_NAMES,
                "fma_genre_ids": FMA_GENRE_IDS,
                "dropped": DROPPED_LABELS,
            },
            indent=2,
        )
        + "\n"
    )

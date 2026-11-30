"""The Finding record describing one detected data-pipeline problem."""

from __future__ import annotations


class Finding:
    """One data-pipeline problem detected during training.

    Fields (check id, severity, evidence, explanation, fixes) are defined when the core is built.
    """

    def __init__(self) -> None:
        raise NotImplementedError("Finding is not implemented yet")

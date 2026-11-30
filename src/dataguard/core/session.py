"""Session that owns the reporter, sampling policy, shared state and registered watchers."""

from __future__ import annotations

from typing import Any


class Session:
    """Collects findings from every loader watched within it.

    Usable as a context manager that prints a summary on exit once implemented.
    """

    def __init__(self, **options: Any) -> None:
        raise NotImplementedError("Session is not implemented yet")


def configure(**options: Any) -> None:
    """Change the settings of the default global session.

    Args:
        **options: Session settings such as the reporting mode or sampling policy.

    Raises:
        NotImplementedError: Always, until sessions are implemented.
    """
    raise NotImplementedError("configure() is not implemented yet")

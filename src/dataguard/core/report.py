"""Reporting of findings to the log, the console, JSON and a self-contained HTML page."""

from __future__ import annotations

import html
import io
import json
import logging
import sys
import threading
from pathlib import Path
from typing import IO, Any

from dataguard.core.finding import Finding, FindingStore

logger = logging.getLogger("dataguard")

MODES = ("warn", "raise", "silent")

_LOG_LEVEL = {"error": logging.ERROR, "warning": logging.WARNING, "info": logging.INFO}


class DataGuardError(RuntimeError):
    """Raised in ``mode="raise"`` when an error-severity finding is detected."""

    def __init__(self, finding: Finding) -> None:
        super().__init__(format_finding(finding))
        self.finding = finding


def format_finding(finding: Finding, framework: str | None = None) -> str:
    """Render a finding as a few lines of plain text.

    Args:
        finding: The finding to render.
        framework: If given and a fix exists for it, include only that fix.

    Returns:
        Multi-line text.
    """
    where = f"{finding.split}, step {finding.first_step}"
    if finding.leaf:
        where += f", leaf {finding.leaf!r}"
    lines = [
        f"DataGuard [{finding.severity}] {finding.check_id}: {finding.title} ({where})",
        f"  {finding.explanation}",
    ]
    if finding.evidence:
        ev = ", ".join(f"{k}={v}" for k, v in finding.evidence.items())
        lines.append(f"  evidence: {ev}")
    fixes = finding.fix
    if framework and framework in fixes:
        fixes = {framework: fixes[framework]}
    for fw, snippet in fixes.items():
        snippet_lines = snippet.strip().splitlines()
        lines.append(f"  fix ({fw}): {snippet_lines[0]}")
        lines.extend(f"    {s}" for s in snippet_lines[1:])
    return "\n".join(lines)


class Reporter:
    """Turns findings into log messages, exceptions and reports.

    Modes:
        ``"warn"``: log each new finding once (and print it with rich if enabled).
        ``"raise"``: like warn, and raise :class:`DataGuardError` on the first error.
        ``"silent"``: only collect findings for :meth:`summary` and exports.
    """

    def __init__(self, mode: str = "warn", rich: bool = False) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.rich = rich
        self.enabled = True
        self.store = FindingStore()
        self._pending: DataGuardError | None = None
        self._lock = threading.Lock()

    def report(self, finding: Finding, framework: str | None = None) -> Finding:
        """Record a finding and announce it if it is new.

        In raise mode an error-severity finding is stored as pending and raised by
        :meth:`raise_pending` on the training thread, since checks may run in the background.

        Args:
            finding: The sighting to record.
            framework: Framework whose fix to show.

        Returns:
            The stored, deduplicated finding.
        """
        stored, is_new = self.store.add(finding)
        if not is_new or self.mode == "silent":
            return stored
        if self.enabled:
            self._announce(stored, framework)
        if self.mode == "raise" and stored.severity == "error":
            with self._lock:
                if self._pending is None:
                    self._pending = DataGuardError(stored)
        return stored

    def raise_pending(self) -> None:
        """Raise the pending :class:`DataGuardError`, if any, and clear it."""
        if self._pending is None:
            return
        with self._lock:
            err, self._pending = self._pending, None
        if err is not None:
            raise err

    def findings(self) -> list[Finding]:
        """Return all findings, worst first."""
        return self.store.all()

    def summary(self, file: IO[str] | None = None, print_it: bool = True) -> str:
        """Build (and by default print) a table of all findings.

        Columns: severity, check, split, first step, count and a one-line explanation.

        Args:
            file: Stream to print to; defaults to stdout.
            print_it: Print the table as well as returning it.

        Returns:
            The table as plain text.
        """
        rows: list[tuple[str, ...]] = [
            (f.severity, f.check_id, f.split, str(f.first_step), str(f.count), f.one_line())
            for f in self.findings()
        ]
        text = _plain_table(rows)
        if print_it and self.enabled:
            out = file or sys.stdout
            if self.rich and rows and _print_rich_table(rows, out):
                return text
            print(text, file=out)
        return text

    def to_json(self, path: str | Path) -> Path:
        """Write all findings to ``path`` as JSON and return the path."""
        target = Path(path)
        payload = {"findings": [f.to_dict() for f in self.findings()]}
        target.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
        return target

    def to_html(self, path: str | Path, title: str = "DataGuard report") -> Path:
        """Write a single self-contained HTML report to ``path`` and return the path."""
        target = Path(path)
        target.write_text(render_html(self.findings(), title), encoding="utf-8")
        return target

    def _announce(self, finding: Finding, framework: str | None) -> None:
        if self.rich and _print_rich_finding(finding, framework):
            return
        logger.log(_LOG_LEVEL[finding.severity], "%s", format_finding(finding, framework))


_HEADERS = ("severity", "check", "split", "first step", "count", "explanation")


def _plain_table(rows: list[tuple[str, ...]]) -> str:
    if not rows:
        return "DataGuard: no findings."
    widths = [len(h) for h in _HEADERS]
    for row in rows:
        widths = [max(w, len(c)) for w, c in zip(widths, row, strict=True)]
    widths[-1] = len(_HEADERS[-1])  # The explanation is left ragged so the table stays narrow.
    buf = io.StringIO()
    fmt = "  ".join(f"{{:<{w}}}" for w in widths[:-1]) + "  {}"
    buf.write(fmt.format(*_HEADERS) + "\n")
    buf.write("  ".join("-" * w for w in widths) + "\n")
    for row in rows:
        buf.write(fmt.format(*row) + "\n")
    return buf.getvalue().rstrip("\n")


def _print_rich_table(rows: list[tuple[str, ...]], out: IO[str]) -> bool:
    try:
        from rich.console import Console
        from rich.table import Table
    except ImportError:
        return False
    table = Table(title="DataGuard findings")
    for header in _HEADERS:
        table.add_column(header)
    for row in rows:
        table.add_row(*row)
    Console(file=out).print(table)
    return True


def _print_rich_finding(finding: Finding, framework: str | None) -> bool:
    try:
        from rich.console import Console
        from rich.panel import Panel
    except ImportError:
        return False
    color = {"error": "red", "warning": "yellow", "info": "blue"}[finding.severity]
    Console(stderr=True).print(
        Panel(format_finding(finding, framework), border_style=color, expand=False)
    )
    return True


_CSS = """
body{font-family:system-ui,sans-serif;margin:2rem;color:#1f2328;background:#fff}
h1{font-size:1.4rem}table{border-collapse:collapse;width:100%}
th,td{border-bottom:1px solid #d0d7de;padding:.5rem;text-align:left;vertical-align:top}
th{background:#f6f8fa}.error{color:#b42318;font-weight:600}.warning{color:#9a6700;font-weight:600}
.info{color:#0969da}pre{background:#f6f8fa;padding:.5rem;overflow-x:auto;margin:.25rem 0}
details{margin-top:.25rem}code{font-size:.85em}
"""


def render_html(findings: list[Finding], title: str = "DataGuard report") -> str:
    """Return a self-contained HTML page listing ``findings`` (no external assets)."""
    esc = html.escape
    rows = []
    for f in findings:
        evidence = ", ".join(f"{esc(k)}={esc(str(v))}" for k, v in f.evidence.items())
        fixes = "".join(
            f"<div><b>{esc(fw)}</b><pre><code>{esc(code)}</code></pre></div>"
            for fw, code in f.fix.items()
        )
        rows.append(
            f'<tr><td class="{esc(f.severity)}">{esc(f.severity)}</td>'
            f"<td>{esc(f.check_id)}<br><small>{esc(f.title)}</small></td>"
            f"<td>{esc(f.split)}</td><td>{f.first_step}</td><td>{f.count}</td>"
            f"<td>{esc(f.explanation)}<details><summary>evidence and fixes</summary>"
            f"<p><code>{evidence}</code></p>{fixes}</details></td></tr>"
        )
    body = (
        "<p>No findings.</p>"
        if not rows
        else "<table><thead><tr>"
        + "".join(f"<th>{h}</th>" for h in _HEADERS)
        + "</tr></thead><tbody>"
        + "".join(rows)
        + "</tbody></table>"
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>{esc(title)}</title><style>{_CSS}</style></head>"
        f"<body><h1>{esc(title)}</h1>{body}</body></html>"
    )


def findings_from_json(path: str | Path) -> list[dict[str, Any]]:
    """Load the finding dicts written by :meth:`Reporter.to_json`."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    findings: list[dict[str, Any]] = data["findings"]
    return findings

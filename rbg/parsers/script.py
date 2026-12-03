"""Parse Python scripts into the same auditable structure as notebooks.

Why
---
RBG's checks are source-text and output-text analyses over a ``Notebook``
object, so they work on any Python source once it is segmented. Audited
analyses increasingly live in ``.py`` modules rather than notebooks,
especially after a notebook has been hardened for reproducibility — which is
precisely the moment an audit is most useful as a regression gate.

Segmentation
------------
Top-level AST nodes become "cells", so each function, class, or module-level
statement group is its own auditable unit. ``line_offset`` carries the true
file line number into findings, so a reported location points at the file
rather than at an offset inside a synthetic cell.

What is deliberately NOT checked for scripts
--------------------------------------------
Execution-order checks are meaningless here. A script has no execution
counts, and it runs top to bottom by construction — that property is the
reason to move an analysis out of a notebook, so flagging it would invert the
tool's incentive. ``check_reproducibility`` skips those checks when
``source_kind == "script"``.

Variable-overwrite checks are narrowed to module-level code. Reassigning
``model`` inside two different functions is ordinary scoping, not the kernel
state pollution the check was written to catch.
"""

from __future__ import annotations

import ast
from pathlib import Path

from rbg.parsers.notebook import Cell, Notebook


def _segments(source: str) -> list[tuple[str, int, str]]:
    """Split source into (scope, line_offset, text) segments by top-level node.

    Module-level runs are emitted as CONTIGUOUS slices of the file, including
    the blank lines and comments between statements. Contiguity is what makes
    ``line_offset`` arithmetic valid: if intervening lines were dropped, a line
    number inside a segment would no longer correspond to ``offset + n`` in the
    file, and every reported location would drift.

    Falls back to one whole-file segment if the source does not parse, so an
    audit still runs against a file with a syntax error rather than crashing.
    """
    lines = source.split("\n")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [("module", 0, source)]

    if not tree.body:
        return []

    def node_start(node: ast.stmt) -> int:
        """First line of a node, counting decorators as part of the definition."""
        linenos = [node.lineno]
        linenos += [d.lineno for d in getattr(node, "decorator_list", [])]
        return min(linenos) - 1

    out: list[tuple[str, int, str]] = []
    pending_start: int | None = None
    pending_end: int | None = None

    def flush() -> None:
        nonlocal pending_start, pending_end
        if pending_start is not None and pending_end is not None:
            text = "\n".join(lines[pending_start:pending_end])
            if text.strip():
                out.append(("module", pending_start, text))
        pending_start = pending_end = None

    for node in tree.body:
        start = node_start(node)
        end = getattr(node, "end_lineno", node.lineno)

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            flush()
            out.append(("definition", start, "\n".join(lines[start:end])))
        else:
            if pending_start is None:
                pending_start = start
            pending_end = end

    flush()
    return out


def parse_script(path: str | Path) -> Notebook:
    """Parse a ``.py`` file into a :class:`Notebook` for auditing."""
    path = Path(path)
    source = path.read_text()

    cells = [
        Cell(
            index=i,
            cell_type="code",
            source=text,
            outputs=[],
            # A script has no execution counts. Setting 0 rather than None keeps
            # it out of ``unexecuted_cells``, which would otherwise flag every
            # segment of every script as "never executed".
            execution_count=0,
            line_offset=offset,
            scope=scope,
        )
        for i, (scope, offset, text) in enumerate(_segments(source))
    ]

    return Notebook(
        path=path,
        kernel="python (script)",
        language="python",
        cells=cells,
        source_kind="script",
    )

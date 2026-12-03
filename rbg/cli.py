"""CLI for RBG — Rigorous Baseline Governance."""

from __future__ import annotations

import sys
from pathlib import Path

import click

from rbg.audit import run_audit


BANNER = """
\033[1;31m ____  ____   ____
|  _ \\| __ ) / ___|
| |_) |  _ \\| |  _
|  _ <| |_) | |_| |
|_| \\_\\____/ \\____|
\033[0m
\033[2mRigorous Baseline Governance v0.1.0\033[0m
"""


@click.group()
def main():
    """RBG — Automated scientific paper auditor."""
    pass


@main.command()
@click.argument("source", type=click.Path(exists=True))
@click.option(
    "--data", "-d",
    multiple=True,
    type=click.Path(exists=True),
    help="CSV data file(s) to audit alongside the notebook.",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default=None,
    help="Output path for the HTML report.",
)
@click.option(
    "--screenshot/--no-screenshot",
    "take_screenshot",
    default=False,
    help="Capture a PNG screenshot of the report using Playwright.",
)
@click.option(
    "--open/--no-open",
    "open_browser",
    default=True,
    help="Open the report in a browser after generation.",
)
@click.option(
    "--schema",
    "schema_path",
    type=click.Path(exists=True),
    default=None,
    help="JSON file declaring already-log-transformed columns and binary indicators.",
)
@click.option(
    "--min-score",
    type=int,
    default=0,
    help="Exit non-zero if the audit score falls below this value (for CI gating).",
)
def audit(
    source: str,
    data: tuple[str, ...],
    output: str | None,
    take_screenshot: bool,
    open_browser: bool,
    schema_path: str | None,
    min_score: int,
):
    """Run a three-layer audit on a Jupyter notebook or a Python script.

    \b
    Examples:
      rbg audit analysis.ipynb
      rbg audit pipeline.py -d data.csv
      rbg audit analysis.ipynb -d data.csv --screenshot
      rbg audit analysis.ipynb -d data.csv -d controls.csv -o report.html
    """
    click.echo(BANNER)

    data_paths = list(data) if data else None

    schema = None
    if schema_path:
        import json

        schema = json.loads(Path(schema_path).read_text())

    kind = "Script" if Path(source).suffix.lower() == ".py" else "Notebook"
    click.echo(f"  {kind + ':':10} {Path(source).name}")
    if data_paths:
        for dp in data_paths:
            click.echo(f"  Dataset:   {Path(dp).name}")
    click.echo()

    # Run audit
    with click.progressbar(
        length=3,
        label="  Auditing",
        bar_template="  %(label)s  [%(bar)s]  %(info)s",
        fill_char=click.style("#", fg="red"),
        empty_char=" ",
    ) as bar:
        result = run_audit(
            notebook_path=source,
            data_paths=data_paths,
            output_path=output,
            schema=schema,
        )
        bar.update(3)

    click.echo()

    # Score display
    score = result["score"]
    if score >= 80:
        score_color = "green"
        verdict = "CLEAN"
    elif score >= 60:
        score_color = "yellow"
        verdict = "NEEDS WORK"
    elif score >= 40:
        score_color = "red"
        verdict = "SIGNIFICANT ISSUES"
    else:
        score_color = "red"
        verdict = "CRITICAL ISSUES"

    click.echo(f"  Score:     {click.style(str(score), fg=score_color, bold=True)}/100 — {verdict}")
    click.echo(f"  Findings:  {result['total_findings']} total ({result['critical']} critical)")
    click.echo()

    layers = result["layers"]
    click.echo(f"    Layer 1 (Reproducibility):   {layers['reproducibility']} findings")
    click.echo(f"    Layer 2 (Statistics):         {layers['statistics']} findings")
    click.echo(f"    Layer 3 (Data Quality):       {layers['data_quality']} findings")
    click.echo()

    report_path = result["output_path"]
    click.echo(f"  Report:    {report_path}")

    # Screenshot with Playwright
    if take_screenshot:
        screenshot_path = Path(report_path).with_suffix(".png")
        click.echo(f"  Screenshot: {screenshot_path}")
        try:
            _capture_screenshot(report_path, str(screenshot_path))
            click.echo("  Screenshot captured.")
        except Exception as e:
            click.echo(f"  Screenshot failed: {e}")

    # Open in browser
    if open_browser:
        import webbrowser
        webbrowser.open(f"file://{Path(report_path).resolve()}")

    # Exit non-zero when the score is below the threshold, so `rbg audit` can
    # gate a CI job directly without a wrapper script parsing its output.
    if score < min_score:
        click.echo(
            f"  Score {score} is below the --min-score threshold of {min_score}.",
            err=True,
        )
        raise SystemExit(1)


def _capture_screenshot(html_path: str, png_path: str) -> None:
    """Capture a full-page screenshot of an HTML report using Playwright."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1024, "height": 768})
        page.goto(f"file://{Path(html_path).resolve()}")
        # Wait for any CSS transitions
        page.wait_for_timeout(500)
        # Full page screenshot
        page.screenshot(path=png_path, full_page=True)
        browser.close()


@main.command()
@click.argument("directory", type=click.Path(exists=True), default=".")
@click.option("--output", "-o", type=click.Path(), default="batch_audit.html")
def batch(directory: str, output: str):
    """Audit every notebook and script in a directory."""
    click.echo(BANNER)

    notebooks = sorted(Path(directory).rglob("*.ipynb")) + sorted(
        p for p in Path(directory).rglob("*.py")
        if ".venv" not in p.parts and "__pycache__" not in p.parts
    )
    if not notebooks:
        click.echo("  No .ipynb or .py files found.")
        return

    click.echo(f"  Found {len(notebooks)} auditable files\n")

    results = []
    for nb_path in notebooks:
        try:
            # Find co-located CSV files
            csvs = list(nb_path.parent.glob("*.csv"))
            result = run_audit(
                notebook_path=str(nb_path),
                data_paths=[str(c) for c in csvs] if csvs else None,
            )
            results.append(result)
            score = result["score"]
            icon = "+" if score >= 60 else "!"
            click.echo(f"  [{icon}] {nb_path.name}: {score}/100 ({result['total_findings']} findings)")
        except Exception as e:
            click.echo(f"  [x] {nb_path.name}: ERROR — {e}")

    click.echo(f"\n  Individual reports written alongside each notebook.")


if __name__ == "__main__":
    main()

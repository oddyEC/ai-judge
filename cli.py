"""CLI interface for the Judge Agent using Typer + Rich."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich import box

app = typer.Typer(
    name="judge",
    help="🧑‍⚖️ AI Judge Agent – Evaluate content for authenticity, virality & distribution.",
    add_completion=False,
)
console = Console()


# ── Helpers ───────────────────────────────────────────────────────────────────


def _run(coro):
    """Run an async coroutine from synchronous Typer land."""
    return asyncio.run(coro)


def _render_result(result) -> None:
    """Pretty-print a JudgeResult to the terminal using Rich."""
    # Summary
    console.print()
    console.print(
        Panel(
            f"[bold]{result.summary}[/bold]\n"
            f"[dim]Content type: {result.content_type.value}[/dim]",
            title="📋 Content Summary",
            border_style="blue",
        )
    )

    # Authenticity
    label_color = {
        "ai-generated": "red",
        "human-generated": "green",
        "mixed": "yellow",
    }.get(result.authenticity.label.value, "white")

    auth_table = Table(box=box.ROUNDED, show_header=False, padding=(0, 2))
    auth_table.add_column("Key", style="bold cyan", width=14)
    auth_table.add_column("Value")
    auth_table.add_row("Prediction", f"[bold {label_color}]{result.authenticity.label.value}[/]")
    auth_table.add_row("Confidence", f"{result.authenticity.confidence:.0%}")
    auth_table.add_row("Reasoning", result.authenticity.reasoning)
    if result.authenticity.signals:
        auth_table.add_row("Signals", "\n".join(f"• {s}" for s in result.authenticity.signals))

    console.print(Panel(auth_table, title="🔍 Authenticity", border_style="magenta"))

    # Virality
    score = result.virality.score
    bar_len = int(score * 3)
    bar = "█" * bar_len + "░" * (30 - bar_len)
    score_color = "red" if score < 4 else "yellow" if score < 7 else "green"

    vir_table = Table(box=box.ROUNDED, show_header=False, padding=(0, 2))
    vir_table.add_column("Key", style="bold cyan", width=14)
    vir_table.add_column("Value")
    vir_table.add_row("Score", f"[bold {score_color}]{score:.1f}/10[/]  {bar}")
    vir_table.add_row("Reasoning", result.virality.reasoning)
    if result.virality.strengths:
        vir_table.add_row("Strengths", "\n".join(f"✅ {s}" for s in result.virality.strengths))
    if result.virality.weaknesses:
        vir_table.add_row("Weaknesses", "\n".join(f"⚠️  {s}" for s in result.virality.weaknesses))

    console.print(Panel(vir_table, title="📈 Virality", border_style="green"))

    # Distribution
    dist_table = Table(box=box.ROUNDED, padding=(0, 1))
    dist_table.add_column("Audience", style="bold")
    dist_table.add_column("Platform", style="cyan")
    dist_table.add_column("Why", style="dim")

    for seg in result.distribution.segments:
        dist_table.add_row(seg.name, seg.platform, seg.relevance)

    console.print(Panel(dist_table, title="🎯 Distribution", border_style="yellow"))

    if result.distribution.recommended_platforms:
        console.print(
            f"  [bold]Recommended platforms:[/bold] "
            + ", ".join(result.distribution.recommended_platforms)
        )
    console.print(f"  [dim]{result.distribution.reasoning}[/dim]")
    console.print()


# ── Commands ──────────────────────────────────────────────────────────────────


@app.command()
def text(
    content: str = typer.Argument(
        None,
        help="Text to evaluate. Omit to read from stdin.",
    ),
    file: Path | None = typer.Option(
        None,
        "--file",
        "-f",
        help="Read text from a file instead.",
    ),
    output_json: bool = typer.Option(
        False,
        "--json",
        "-j",
        help="Output raw JSON instead of pretty-printed results.",
    ),
):
    """Evaluate TEXT content."""
    from judge.agent import JudgeAgent

    # Resolve input
    if file:
        if not file.exists():
            console.print(f"[red]File not found: {file}[/red]")
            raise typer.Exit(1)
        content = file.read_text(encoding="utf-8")
    elif content is None:
        if sys.stdin.isatty():
            console.print("[yellow]Enter text (Ctrl+D / Ctrl+Z to finish):[/yellow]")
        content = sys.stdin.read()

    if not content or not content.strip():
        console.print("[red]No content provided.[/red]")
        raise typer.Exit(1)

    with console.status("[bold green]Analyzing text...[/bold green]"):
        agent = JudgeAgent()
        result = _run(agent.judge_text(content))

    if output_json:
        console.print_json(result.model_dump_json(indent=2))
    else:
        _render_result(result)


@app.command()
def video(
    source: str = typer.Argument(
        ...,
        help="Video URL or local file path to evaluate.",
    ),
    output_json: bool = typer.Option(
        False,
        "--json",
        "-j",
        help="Output raw JSON instead of pretty-printed results.",
    ),
):
    """Evaluate VIDEO content (URL or local file)."""
    from judge.agent import JudgeAgent

    with console.status("[bold green]Analyzing video...[/bold green]"):
        agent = JudgeAgent()
        result = _run(agent.judge_video(source))

    if output_json:
        console.print_json(result.model_dump_json(indent=2))
    else:
        _render_result(result)


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="Bind host."),
    port: int = typer.Option(8000, help="Bind port."),
):
    """Start the REST API server."""
    import uvicorn

    console.print(f"[bold green]Starting API server on {host}:{port}[/bold green]")
    console.print(f"[dim]Docs available at http://{host}:{port}/docs[/dim]")
    uvicorn.run("api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()

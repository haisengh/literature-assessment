"""CLI entry point for LitVISTA."""
import json
import logging
import os
import sys
from pathlib import Path

import click
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

load_dotenv()

console = Console()


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@click.group()
def cli():
    """LitVISTA: Computational Narratology Engine powered by Claude."""
    pass


@cli.command()
@click.argument("file", type=click.Path(exists=True, readable=True, path_type=Path))
@click.option("--title", "-t", default=None, help="Title of the work (default: filename)")
@click.option("--output-dir", "-o", default="./results", type=click.Path(), help="Output directory")
@click.option("--api-key", envvar="ANTHROPIC_API_KEY", default=None, help="Anthropic API key")
@click.option("--plot/--no-plot", default=True, help="Generate tension curve plot")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
def analyze(file: Path, title: str | None, output_dir: str, api_key: str | None, plot: bool, verbose: bool):
    """Analyze a literary text for narrative tension topology."""
    _setup_logging(verbose)

    if not api_key:
        console.print("[red]Error:[/red] ANTHROPIC_API_KEY not set. Use --api-key or set the environment variable.")
        sys.exit(1)

    title = title or file.stem
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Read text
    try:
        text = file.read_text(encoding="utf-8")
    except Exception as e:
        console.print(f"[red]Error reading file:[/red] {e}")
        sys.exit(1)

    console.print(Panel(
        f"[bold cyan]LitVISTA Narrative Tension Engine[/bold cyan]\n"
        f"Analyzing: [yellow]{title}[/yellow] ({len(text):,} chars)",
        border_style="cyan",
    ))

    # Run analysis
    from .engine import NarrativeTensionEngine

    engine = NarrativeTensionEngine(api_key=api_key)

    with console.status("[bold green]Running 5-stage narrative analysis...", spinner="dots"):
        try:
            result = engine.analyze(text, title=title)
        except Exception as e:
            console.print(f"[red]Analysis failed:[/red] {e}")
            if verbose:
                import traceback
                traceback.print_exc()
            sys.exit(1)

    # Save JSON
    json_path = output_path / f"{file.stem}_analysis.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result.model_dump(), f, ensure_ascii=False, indent=2, default=str)
    console.print(f"[green]✓[/green] Analysis saved: {json_path}")

    # Save plot
    if plot:
        from .visualization import plot_analysis
        png_path = output_path / f"{file.stem}_tension_curve.png"
        plot_analysis(result, png_path)
        console.print(f"[green]✓[/green] Tension curve saved: {png_path}")

    # Print summary
    _print_summary(result)


def _print_summary(result) -> None:
    console.print()
    console.print(Panel("[bold]Analysis Summary[/bold]", border_style="green"))

    # Metrics table
    table = Table(box=box.ROUNDED, show_header=True, header_style="bold magenta")
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", justify="right")

    m = result.metrics
    table.add_row("Anchors", str(result.anchor_count))
    table.add_row("Edges", str(result.edge_count))
    table.add_row("Graph Density", f"{m.density:.3f}")
    table.add_row("Avg Clustering", f"{m.avg_clustering:.3f}")
    table.add_row("LRD Ratio", f"{m.lrd_ratio:.3f}")
    table.add_row("Topological Depth Score", f"{m.topological_depth_score:.3f}")
    table.add_row("Homogeneity Score", f"{m.homogeneity_score:.3f}")
    table.add_row("Role Entropy", f"{m.role_entropy:.3f}")
    table.add_row("Mean Tension", f"{result.tension_curve.mean_tension:.3f}")
    table.add_row("Tension Variance", f"{result.tension_curve.tension_variance:.3f}")
    table.add_row("Narrative Peaks", str(len(result.tension_curve.peak_positions)))
    console.print(table)

    # Role distribution
    console.print()
    console.print("[bold]VISTA Role Distribution:[/bold]")
    role_colors = {"PULSE": "red", "PAUSE": "blue", "TENSION": "yellow", "RESOLUTION": "green", "TRANSITION": "magenta"}
    for role, count in sorted(result.role_distribution.items()):
        color = role_colors.get(role, "white")
        bar = "█" * count
        console.print(f"  [{color}]{role:12s}[/{color}] {count:3d}  {bar}")

    # Recommendations
    if result.recommendations:
        console.print()
        console.print("[bold]Top Recommendations:[/bold]")
        priority_style = {"high": "red", "medium": "yellow", "low": "cyan"}
        for i, rec in enumerate(result.recommendations[:5], 1):
            style = priority_style.get(rec.priority, "white")
            console.print(f"  [{style}]{i}. [{rec.priority.upper()}][/{style}] {rec.category}: {rec.description}")


def main():
    cli()


if __name__ == "__main__":
    main()

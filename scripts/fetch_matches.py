#!/usr/bin/env python3
"""
CLI Coaching Script
Usage: python scripts/fetch_matches.py --player "PlayerName#NA1" --count 15
"""

import sys
import os
import asyncio
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import track
from dotenv import load_dotenv

load_dotenv()

from src.api.henrik_client import HenrikClient
from src.utils.match_parser import parse_henrik_match, aggregate_profile
from src.agents.coach_agent import CoachAgent

app = typer.Typer()
console = Console()


@app.command()
def analyze(
    player: str = typer.Option(..., "--player", "-p", help="Riot ID e.g. PlayerName#NA1"),
    count: int = typer.Option(10, "--count", "-c", help="Number of matches (max 20)"),
    region: str = typer.Option("na", "--region", "-r", help="Region: na|eu|ap|kr"),
    question: str = typer.Option("", "--ask", "-q", help="Ask the coach a specific question"),
):
    """Fetch real Valorant match data and get AI coaching via CLI."""

    console.print(Panel(
        f"[bold cyan]ValoBrain AI Coach[/]\nAnalyzing: [yellow]{player}[/] | Region: {region} | Matches: {count}",
        border_style="cyan"
    ))

    name, tag = (player.split("#", 1) + ["NA1"])[:2]

    # Fetch matches
    console.print(f"\n[cyan]Fetching matches for {name}#{tag}...[/]")
    henrik = HenrikClient()

    try:
        matches_raw = asyncio.run(
            henrik.get_matches(name, tag, region=region, count=count)
        )
    except Exception as e:
        console.print(f"[red]Error fetching matches: {e}[/]")
        console.print("[yellow]Make sure your HENRIK_API_KEY is set in .env[/]")
        raise typer.Exit(1)

    if not matches_raw:
        console.print("[red]No matches found. Check player name and region.[/]")
        raise typer.Exit(1)

    # Parse
    parsed = []
    for m in track(matches_raw, description="Parsing matches..."):
        all_players = m.get("players", {}).get("all_players", [])
        player_data = next(
            (p for p in all_players if p.get("name", "").lower() == name.lower()),
            all_players[0] if all_players else {}
        )
        puuid = player_data.get("puuid", "unknown") if player_data else "unknown"
        stats = parse_henrik_match(m, target_puuid=puuid)
        if stats:
            parsed.append(stats)

    if not parsed:
        console.print("[red]Could not parse any matches.[/]")
        raise typer.Exit(1)

    profile = aggregate_profile(parsed, name, tag, puuid)

    # ── Stats Table ──────────────────────────────────────────────────────────
    console.print(f"\n[bold]📊 Performance Summary — {name}#{tag}[/]")

    stats_table = Table(show_header=True, header_style="bold magenta")
    stats_table.add_column("Metric", style="cyan")
    stats_table.add_column("Value", justify="right")
    stats_table.add_column("Assessment")

    def assess(val, good, bad, fmt="{:.0%}"):
        v = fmt.format(val) if "{" in fmt else str(val)
        if val >= good:
            return v, "🟢 Good"
        elif val <= bad:
            return v, "🔴 Needs work"
        return v, "🟡 Average"

    v, a = assess(profile.win_rate, 0.55, 0.45)
    stats_table.add_row("Win Rate", v, a)
    stats_table.add_row("Avg KDA", f"{profile.avg_kda:.2f}", "🟢 Good" if profile.avg_kda > 1.5 else "🟡 Average")
    stats_table.add_row("Avg ACS", f"{profile.avg_acs:.0f}", "🟢 Good" if profile.avg_acs > 220 else "🟡 Average")
    v, a = assess(profile.avg_hs_pct, 22, 14, "{:.1f}%")
    stats_table.add_row("Headshot %", v, a)
    dmg_str = f"{profile.avg_damage_delta:+.0f}/round"
    stats_table.add_row("Damage Delta", dmg_str,
                        "🟢 Good" if profile.avg_damage_delta > 10 else "🔴 Negative" if profile.avg_damage_delta < -10 else "🟡 Average")

    console.print(stats_table)

    # ── Weaknesses ───────────────────────────────────────────────────────────
    if profile.weaknesses:
        console.print("\n[bold red]⚠️  Identified Weaknesses:[/]")
        for w in profile.weaknesses:
            console.print(f"  • {w}")

    if profile.strengths:
        console.print("\n[bold green]✅ Strengths:[/]")
        for s in profile.strengths:
            console.print(f"  • {s}")

    # ── Recent Matches ───────────────────────────────────────────────────────
    console.print("\n[bold]🎮 Recent Matches:[/]")
    match_table = Table(show_header=True, header_style="bold")
    match_table.add_column("Result")
    match_table.add_column("Agent")
    match_table.add_column("Map")
    match_table.add_column("KDA", justify="right")
    match_table.add_column("ACS", justify="right")
    match_table.add_column("HS%", justify="right")

    for m in profile.recent_matches[:10]:
        result = "[green]W[/]" if m.won else "[red]L[/]"
        match_table.add_row(
            result, m.agent, m.map_name,
            f"{m.kills}/{m.deaths}/{m.assists}",
            f"{m.acs:.0f}",
            f"{m.headshot_pct:.0f}%"
        )
    console.print(match_table)

    # ── AI Coaching ──────────────────────────────────────────────────────────
    console.print("\n[bold cyan]🤖 Generating AI coaching...[/]")
    coach = CoachAgent()

    q = question or "What are the most important things I should focus on to improve my rank?"
    with console.status("[cyan]AI coach is analyzing your performance...[/]"):
        result = coach.coach(profile, question=q)

    console.print(Panel(
        result.get("coaching_response", "No response generated."),
        title="[bold cyan]🧠 ValoBrain Coaching Report[/]",
        border_style="cyan",
        padding=(1, 2),
    ))

    console.print(
        "\n[dim]Tip: Run[/] [cyan]streamlit run src/ui/dashboard.py[/] "
        "[dim]for the full interactive dashboard[/]"
    )


if __name__ == "__main__":
    app()

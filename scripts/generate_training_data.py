"""
Generate Training Data for QLoRA Fine-tuning
Fetches real match data and generates coaching instruction-response pairs.

Usage: python scripts/generate_training_data.py --players "Player1#NA1,Player2#NA1"
"""

import sys
import os
import asyncio
import json
import typer
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from pathlib import Path
from loguru import logger
from dotenv import load_dotenv
load_dotenv()

from src.api.henrik_client import HenrikClient
from src.utils.match_parser import parse_henrik_match, aggregate_profile
from src.agents.coach_agent import CoachAgent, CoachAgent

app = typer.Typer()


COACHING_PROMPTS = [
    "What are the most important things I should focus on to improve?",
    "How can I improve my headshot percentage?",
    "Why do I keep losing rounds even when I'm fragging well?",
    "What agents should I be playing based on my stats?",
    "How can I improve my clutch rate?",
    "I feel like I'm not improving. What should I drill specifically?",
]


@app.command()
def generate(
    players: str = typer.Option("", "--players", help="Comma-separated Riot IDs e.g. 'Player1#NA1,Player2#NA1'"),
    region: str = typer.Option("na", "--region"),
    output: str = typer.Option("./data/processed/training_data.json", "--output"),
    count: int = typer.Option(15, "--count", help="Matches per player"),
):
    """Generate QLoRA training data from real Valorant match histories."""

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    examples = []
    coach = CoachAgent()
    henrik = HenrikClient()

    if not players:
        logger.warning("No players specified. Generating synthetic examples only.")
        _generate_synthetic_examples(examples)
    else:
        player_list = [p.strip() for p in players.split(",")]
        for player_id in player_list:
            name, tag = (player_id.split("#", 1) + ["NA1"])[:2]
            logger.info(f"Processing {name}#{tag}...")
            try:
                matches_raw = asyncio.run(
                    henrik.get_matches(name, tag, region=region, count=count)
                )
                parsed = []
                for m in matches_raw:
                    all_players = m.get("players", {}).get("all_players", [])
                    p_data = next(
                        (p for p in all_players if p.get("name", "").lower() == name.lower()),
                        all_players[0] if all_players else {}
                    )
                    if p_data:
                        stats = parse_henrik_match(m, target_puuid=p_data.get("puuid", ""))
                        if stats:
                            parsed.append(stats)

                if parsed:
                    profile = aggregate_profile(parsed, name, tag, parsed[0].puuid)
                    profile_text = CoachAgent._build_profile_text(profile)

                    for question in COACHING_PROMPTS[:3]:
                        result = coach.coach(profile, question=question)
                        response = result.get("coaching_response", "")
                        if response and len(response) > 100:
                            examples.append({
                                "instruction": f"Valorant player stats:\n{profile_text}\n\nQuestion: {question}",
                                "response": response,
                            })
                            logger.info(f"  ✓ Generated example for {question[:40]}...")
            except Exception as e:
                logger.warning(f"Failed to process {player_id}: {e}")

    _generate_synthetic_examples(examples)

    out_path.write_text(json.dumps(examples, indent=2))
    logger.success(f"Saved {len(examples)} training examples to {output}")
    logger.info(f"Run fine-tuning: python scripts/finetune.py --data {output}")


def _generate_synthetic_examples(examples: list):
    """Add hand-crafted synthetic examples for edge cases."""
    synthetic = [
        {
            "instruction": "Player has 8% headshot rate, 1.2 KDA, and is Gold 2. Their most played agent is Sage.",
            "response": "Playing Sage with 8% headshot rate means you're relying entirely on utility and healing, which limits your carry potential. Your 1.2 KDA is stable but not enough to climb. Two changes: switch to a duelist for 10 games (try Reyna — forgiving kit, straightforward value) to force yourself to duel more, and in aim training, every session should start with 5 minutes of crosshair placement on walls at head height before you touch bots. Sage is a great agent — but at Gold, you need to be able to win your own duels first.",
        },
        {
            "instruction": "Player won 7 of their last 10 games but is crying about their KDA. Is KDA important?",
            "response": "Your win rate is the only number that moves your RR. If you're winning 70% of games, your KDA isn't your problem — it's a distraction. KDA matters as a signal, not a target. A 1.4 KDA player who makes good rotations, calls clutch info, and trades well is more valuable than a 2.1 KDA player who hard ints for kills. Stop watching your KDA mid-game — it's making you play selfishly. Play to win rounds.",
        },
        {
            "instruction": "Valorant player just ranked up from Silver 1 to Silver 2 after a 10-game win streak. What do they need to maintain progress?",
            "response": "Congratulations! The trap after a win streak is playing loose — you start believing your mechanics are better than they are. Maintain the mindset that got you here: consistent crosshair placement, not peeking without info, and communicating what you see. The next 5 games will be harder — Silver 2 lobbies are noticeably different. If you drop a few, don't panic or change your whole playstyle. Reset your routine: aim train for 10 minutes before each session, and focus on the process, not the rank. The rank will follow.",
        },
    ]
    examples.extend(synthetic)
    logger.info(f"Added {len(synthetic)} synthetic training examples")


if __name__ == "__main__":
    app()

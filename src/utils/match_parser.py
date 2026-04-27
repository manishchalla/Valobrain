"""
Match Parser
Converts raw Riot/Henrik API responses into clean, ML-ready stat dictionaries.
"""

from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
from collections import Counter
from src.utils.logger import logger


@dataclass
class PlayerMatchStats:
    """Clean stats for one player in one match."""
    match_id: str
    puuid: str
    game_name: str
    tag_line: str
    agent: str
    map_name: str
    mode: str
    won: bool
    rounds_played: int

    # Performance
    kills: int = 0
    deaths: int = 0
    assists: int = 0
    kda: float = 0.0
    acs: float = 0.0           # Average Combat Score
    damage_dealt: int = 0
    damage_received: int = 0
    damage_delta: float = 0.0  # dealt - received per round

    # Aim
    headshots: int = 0
    bodyshots: int = 0
    legshots: int = 0
    headshot_pct: float = 0.0

    # Economy
    avg_spend: float = 0.0
    first_bloods: int = 0
    first_deaths: int = 0

    # Clutch
    clutches_won: int = 0
    clutches_attempted: int = 0
    clutch_rate: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    def to_coaching_text(self) -> str:
        """
        Returns a human-readable performance summary.
        Used as context for the LLM coaching prompt.
        """
        result = "Won" if self.won else "Lost"
        return (
            f"Match on {self.map_name} as {self.agent} — {result}\n"
            f"KDA: {self.kills}/{self.deaths}/{self.assists} (KDA ratio: {self.kda:.2f})\n"
            f"ACS: {self.acs:.0f} | HS%: {self.headshot_pct:.1f}%\n"
            f"Damage delta per round: {self.damage_delta:+.0f}\n"
            f"First Bloods: {self.first_bloods} | First Deaths: {self.first_deaths}\n"
            f"Clutches: {self.clutches_won}/{self.clutches_attempted}"
        )


@dataclass
class PlayerProfile:
    """Aggregated stats across multiple matches."""
    game_name: str
    tag_line: str
    puuid: str
    total_matches: int = 0
    win_rate: float = 0.0
    avg_kda: float = 0.0
    avg_acs: float = 0.0
    avg_hs_pct: float = 0.0
    avg_damage_delta: float = 0.0
    avg_first_blood_rate: float = 0.0
    avg_first_death_rate: float = 0.0
    avg_clutch_rate: float = 0.0
    most_played_agents: list = field(default_factory=list)
    best_maps: list = field(default_factory=list)
    worst_maps: list = field(default_factory=list)
    recent_matches: list = field(default_factory=list)

    # Identified weaknesses (used by coaching agent)
    weaknesses: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)

    def identify_weaknesses(self):
        """Heuristic weakness detection — feeds the coaching agent."""
        self.weaknesses = []
        self.strengths = []

        if self.avg_hs_pct < 15:
            self.weaknesses.append(f"low headshot rate ({self.avg_hs_pct:.1f}%) — crosshair placement needs work")
        elif self.avg_hs_pct > 25:
            self.strengths.append(f"excellent headshot rate ({self.avg_hs_pct:.1f}%)")

        if self.avg_damage_delta < -20:
            self.weaknesses.append(f"negative damage delta ({self.avg_damage_delta:+.0f}) — trading poorly")
        elif self.avg_damage_delta > 20:
            self.strengths.append(f"strong damage delta ({self.avg_damage_delta:+.0f}) — winning trades")

        if self.avg_first_death_rate > 0.3:
            self.weaknesses.append(f"dying first too often ({self.avg_first_death_rate:.0%}) — over-peeking or bad positioning")

        if self.avg_first_blood_rate > 0.25:
            self.strengths.append(f"good entry fragging ({self.avg_first_blood_rate:.0%} first blood rate)")

        if self.win_rate < 0.45:
            self.weaknesses.append(f"below average win rate ({self.win_rate:.0%}) — decision-making or communication issues")

        if self.avg_clutch_rate < 0.1 and self.total_matches > 5:
            self.weaknesses.append(f"low clutch conversion ({self.avg_clutch_rate:.0%}) — struggles under pressure")

        return self


def parse_henrik_match(raw_match: dict, target_puuid: str) -> Optional[PlayerMatchStats]:
    """Parse a Henrik or Riot match response for a specific player."""
    try:
        metadata = raw_match.get("metadata", {})
        players = raw_match.get("players", {}).get("all_players", [])

        player = next(
            (p for p in players if p.get("puuid") == target_puuid),
            None
        )
        if not player:
            # Try matching by name if PUUID not in Henrik response
            logger.debug("PUUID not matched in match response, skipping match.")
            return None

        stats = player.get("stats", {})
        economy = player.get("economy", {})
        shots = {
            "head": stats.get("headshots", 0) or stats.get("headShots", 0),
            "body": stats.get("bodyshots", 0) or stats.get("bodyShots", 0),
            "leg":  stats.get("legshots", 0) or stats.get("legShots", 0),
        }
        total_shots = sum(shots.values()) or 1
        hs_pct = (shots["head"] / total_shots) * 100

        kills = stats.get("kills", 0)
        deaths = max(stats.get("deaths", 1), 1)
        assists = stats.get("assists", 0)
        kda = (kills + assists * 0.5) / deaths

        rounds = metadata.get("rounds_played") or metadata.get("roundsPlayed") or 1
        damage_delta = (
            player.get("damage_made", 0) - player.get("damage_received", 0)
        ) / rounds

        team = (player.get("team") or player.get("teamId") or "Red").lower()
        teams = raw_match.get("teams", {})
        won = teams.get(team, {}).get("has_won", False)

        return PlayerMatchStats(
            match_id=metadata.get("matchid", "") or metadata.get("matchId", ""),
            puuid=target_puuid,
            game_name=player.get("name", ""),
            tag_line=player.get("tag", "") or player.get("tagLine", ""),
            agent=player.get("character", "Unknown"),
            map_name=metadata.get("map", "Unknown") or metadata.get("mapId", "Unknown"),
            mode=metadata.get("mode", "Competitive") or metadata.get("gameMode", "Competitive"),
            won=won,
            rounds_played=rounds,
            kills=kills,
            deaths=stats.get("deaths", 0),
            assists=assists,
            kda=round(kda, 2),
            acs=player.get("stats", {}).get("score", 0) / rounds,
            damage_dealt=player.get("damage_made", 0),
            damage_received=player.get("damage_received", 0),
            damage_delta=round(damage_delta, 1),
            headshots=shots["head"],
            bodyshots=shots["body"],
            legshots=shots["leg"],
            headshot_pct=round(hs_pct, 1),
            avg_spend=economy.get("spent", {}).get("average", 0),
        )
    except Exception as e:
        logger.warning(f"Failed to parse match: {e}")
        return None


def aggregate_profile(matches: list[PlayerMatchStats], game_name: str, tag: str, puuid: str) -> PlayerProfile:
    """Aggregate multiple match stats into a player profile."""
    if not matches:
        return PlayerProfile(game_name=game_name, tag_line=tag, puuid=puuid)

    n = len(matches)
    wins = sum(1 for m in matches if m.won)

    from collections import Counter
    agent_counter = Counter(m.agent for m in matches)
    map_wins: dict[str, list] = {}
    for m in matches:
        map_wins.setdefault(m.map_name, []).append(1 if m.won else 0)

    map_wr = {k: sum(v) / len(v) for k, v in map_wins.items()}
    sorted_maps = sorted(map_wr.items(), key=lambda x: x[1], reverse=True)

    profile = PlayerProfile(
        game_name=game_name,
        tag_line=tag,
        puuid=puuid,
        total_matches=n,
        win_rate=wins / n,
        avg_kda=sum(m.kda for m in matches) / n,
        avg_acs=sum(m.acs for m in matches) / n,
        avg_hs_pct=sum(m.headshot_pct for m in matches) / n,
        avg_damage_delta=sum(m.damage_delta for m in matches) / n,
        avg_first_blood_rate=sum(m.first_bloods for m in matches) / n,
        avg_first_death_rate=sum(m.first_deaths for m in matches) / n,
        avg_clutch_rate=sum(m.clutch_rate for m in matches) / n,
        most_played_agents=[a for a, _ in agent_counter.most_common(3)],
        best_maps=[m for m, _ in sorted_maps[:3]],
        worst_maps=[m for m, _ in sorted_maps[-3:]],
        recent_matches=matches,
    )
    profile.identify_weaknesses()
    return profile

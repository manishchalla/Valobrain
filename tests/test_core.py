"""Tests for ValoBrain core components."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.utils.match_parser import (
    PlayerMatchStats, aggregate_profile, parse_henrik_match
)
from src.memory.player_memory import PlayerMemory
from src.agents.coach_agent import CoachAgent


# ── Match Parser Tests ─────────────────────────────────────────────────────

def make_match(won=True, kills=15, deaths=10, hs_pct=22.0, agent="Jett", map_name="Ascent"):
    return PlayerMatchStats(
        match_id="test-001", puuid="test-puuid",
        game_name="TestPlayer", tag_line="NA1",
        agent=agent, map_name=map_name, mode="Competitive",
        won=won, rounds_played=24,
        kills=kills, deaths=deaths, assists=5,
        kda=round((kills + 2.5) / max(deaths, 1), 2),
        acs=220, damage_dealt=kills * 130, damage_received=deaths * 120,
        damage_delta=(kills * 130 - deaths * 120) / 24,
        headshot_pct=hs_pct,
        headshots=int(kills * hs_pct / 100),
    )


def test_match_stats_kda():
    m = make_match(kills=20, deaths=10)
    assert m.kda > 1.0


def test_match_to_coaching_text():
    m = make_match()
    text = m.to_coaching_text()
    assert "Jett" in text
    assert "Ascent" in text
    assert "KDA" in text


def test_aggregate_profile_weaknesses():
    matches = [make_match(won=False, kills=8, deaths=18, hs_pct=8.0) for _ in range(10)]
    profile = aggregate_profile(matches, "TestPlayer", "NA1", "puuid-123")
    assert profile.total_matches == 10
    assert profile.win_rate == 0.0
    assert any("headshot" in w.lower() for w in profile.weaknesses)


def test_aggregate_profile_strengths():
    matches = [make_match(won=True, kills=22, deaths=8, hs_pct=30.0) for _ in range(10)]
    profile = aggregate_profile(matches, "TestPlayer", "NA1", "puuid-123")
    assert profile.win_rate == 1.0
    assert any("headshot" in s.lower() for s in profile.strengths)


def test_profile_most_played_agents():
    matches = (
        [make_match(agent="Jett") for _ in range(5)] +
        [make_match(agent="Reyna") for _ in range(3)] +
        [make_match(agent="Sage") for _ in range(2)]
    )
    profile = aggregate_profile(matches, "TestPlayer", "NA1", "puuid")
    assert profile.most_played_agents[0] == "Jett"


# ── Memory Tests ───────────────────────────────────────────────────────────

def test_memory_add_and_get(tmp_path):
    mem = PlayerMemory(storage_path=str(tmp_path))
    mem.add("TestPlayer#NA1", "Player struggles with crosshair placement")
    memories = mem.get_all("TestPlayer#NA1")
    assert len(memories) >= 1
    assert any("crosshair" in m.lower() for m in memories)


def test_memory_search(tmp_path):
    mem = PlayerMemory(storage_path=str(tmp_path))
    mem.add("TestPlayer#NA1", "Player has low headshot rate on Ascent")
    mem.add("TestPlayer#NA1", "Player wins clutches on Bind consistently")
    results = mem.search("TestPlayer#NA1", "headshot rate")
    assert len(results) >= 1


def test_memory_session_summary(tmp_path):
    mem = PlayerMemory(storage_path=str(tmp_path))
    mem.add_session_summary("TestPlayer#NA1", "Worked on crosshair placement. HS% improved from 12 to 17.")
    memories = mem.get_all("TestPlayer#NA1")
    assert any("session" in m.lower() or "crosshair" in m.lower() for m in memories)


def test_memory_format_for_prompt(tmp_path):
    mem = PlayerMemory(storage_path=str(tmp_path))
    mem.add("TestPlayer#NA1", "Identified weakness: over-peeking on Bind B site")
    formatted = mem.format_for_prompt("TestPlayer#NA1")
    assert isinstance(formatted, str)
    assert len(formatted) > 0


# ── Coach Agent Profile Text ────────────────────────────────────────────────

def test_build_profile_text():
    matches = [make_match() for _ in range(5)]
    profile = aggregate_profile(matches, "TestPlayer", "NA1", "puuid")
    text = CoachAgent._build_profile_text(profile)
    assert "TestPlayer" in text
    assert "Win rate" in text
    assert "Headshot" in text


# ── Henrik Parser ──────────────────────────────────────────────────────────

def test_parse_henrik_match_missing_player():
    """Should return None if player PUUID not in match."""
    raw = {
        "metadata": {"matchid": "test", "map": "Ascent", "mode": "Competitive", "rounds_played": 24},
        "players": {"all_players": []},
        "teams": {},
    }
    result = parse_henrik_match(raw, target_puuid="nonexistent-puuid")
    assert result is None

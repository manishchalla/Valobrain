"""
Henrik Dev Unofficial Valorant API Client
Docs: https://docs.henrikdev.xyz/
Free tier: generous limits, no OAuth needed for public stats.
Better match detail than official API for dev keys.
"""

import os
import asyncio
from typing import Optional
from src.utils.logger import logger

try:
    from tenacity import retry, stop_after_attempt, wait_exponential
except ImportError:
    logger.warning("tenacity not installed — retry decorators will be disabled")

    def retry(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

    def stop_after_attempt(_):
        return None

    def wait_exponential(*args, **kwargs):
        return None


class HenrikClient:
    """
    Wrapper for Henrik's unofficial Valorant API.
    Returns richer data than the official API on dev keys:
    - MMR history with exact RR changes per match
    - Detailed per-round data
    - Agent win-rates & meta stats
    - Leaderboard positions

    Usage:
        client = HenrikClient()
        profile = await client.get_profile("PlayerName", "NA")
        matches = await client.get_matches("PlayerName", "NA", count=10)
    """

    BASE = "https://api.henrikdev.xyz/valorant"

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("HENRIK_API_KEY", "")
        self._headers = {"Authorization": self.api_key} if self.api_key else {}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8))
    async def _get(self, path: str, params: Optional[dict] = None) -> dict:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError(
                "httpx is required for HenrikClient. Install it with: pip install httpx"
            ) from exc

        url = self.BASE + path
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=self._headers, params=params or {})
            if resp.status_code == 429:
                logger.warning("Henrik rate limit hit. Waiting 5s...")
                await asyncio.sleep(5)
                resp = await client.get(url, headers=self._headers, params=params or {})
            if resp.status_code in (401, 403):
                logger.warning("Henrik key missing or invalid — using unauthenticated mode (lower limits)")
                self._headers = {}
                resp = await client.get(url, params=params or {})
            resp.raise_for_status()
            return resp.json()

    async def get_profile(self, name: str, tag: str) -> dict:
        """
        Get player card, level, region.
        name: in-game name   tag: tagline (e.g. NA1)
        """
        data = await self._get(f"/v2/account/{name}/{tag}")
        return data.get("data", {})

    async def get_mmr(self, name: str, tag: str, region: str = "na") -> dict:
        """Current MMR, tier name, RR, elo."""
        data = await self._get(f"/v2/mmr/{region}/{name}/{tag}")
        return data.get("data", {})

    async def get_mmr_history(self, name: str, tag: str, region: str = "na") -> list:
        """
        RR change per match — great for showing win/loss streaks,
        which the coaching agent uses to detect tilt patterns.
        """
        data = await self._get(f"/v1/mmr-history/{region}/{name}/{tag}")
        return data.get("data", [])

    async def get_matches(self, name: str, tag: str, region: str = "na", count: int = 10) -> list:
        """
        Recent competitive matches with full stats.
        Returns kills, deaths, assists, HS%, score, agent, map, round data.
        """
        data = await self._get(
            f"/v3/matches/{region}/{name}/{tag}",
            params={"mode": "competitive", "size": min(count, 20)},
        )
        matches = data.get("data", [])
        logger.info(f"Henrik: fetched {len(matches)} matches for {name}#{tag}")
        return matches

    async def get_agent_stats(self, name: str, tag: str, region: str = "na") -> list:
        """
        Win-rate, KDA, HS%, average score by agent.
        Used by the agent-picker specialist to recommend what to play.
        """
        data = await self._get(f"/v1/by-puuid/lifetime/matches/{region}/{name}/{tag}")
        return data.get("data", [])

    async def get_leaderboard(self, region: str = "na", start: int = 0) -> list:
        """Top ranked players — useful for comparing player to the meta."""
        data = await self._get(f"/v1/leaderboard/{region}", params={"start": start})
        return data.get("data", [])

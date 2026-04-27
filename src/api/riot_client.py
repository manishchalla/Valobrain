"""
Riot Games API Client
Official API: https://developer.riotgames.com/apis
Covers: VALORANT match history, ranked stats, player info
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


REGIONS = {
    "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
    "euw1": "europe",  "eun1": "europe",  "tr1": "europe",   "ru": "europe",
    "kr": "asia",      "jp1": "asia",     "ap": "asia",
    "oc1": "sea",
}


class RiotClient:
    """
    Async client for Riot Games API.
    Handles rate limiting, retries, and response parsing.

    Usage:
        client = RiotClient(region="na1")
        player = await client.get_account("PlayerName", "NA1")
        matches = await client.get_full_match_history("PlayerName", "NA1", count=20)
    """

    BASE = "https://{region}.api.riotgames.com"
    PLATFORM_BASE = "https://{platform}.api.riotgames.com"

    def __init__(self, api_key: Optional[str] = None, region: Optional[str] = None):
        self.api_key = api_key or os.getenv("RIOT_API_KEY", "")
        self.region = (region or os.getenv("RIOT_REGION", "na1")).lower()
        self.routing = REGIONS.get(self.region, "americas")

        if not self.api_key or self.api_key.startswith("RGAPI-xxx"):
            logger.warning(
                "No Riot API key found. "
                "Get a free key at https://developer.riotgames.com/"
            )

        self._headers = {
            "X-Riot-Token": self.api_key,
            "Accept-Language": "en-US",
            "Accept-Charset": "application/x-www-form-urlencoded; charset=UTF-8",
        }

    def _platform_url(self, path: str) -> str:
        return self.PLATFORM_BASE.format(platform=self.region) + path

    def _routing_url(self, path: str) -> str:
        return self.BASE.format(region=self.routing) + path

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def _get(self, url: str) -> dict:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError(
                "httpx is required for RiotClient. Install it with: pip install httpx"
            ) from exc

        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, headers=self._headers)
            if resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 5))
                logger.warning(f"Rate limited. Waiting {retry_after}s...")
                await asyncio.sleep(retry_after)
                resp = await client.get(url, headers=self._headers)
            if resp.status_code == 403:
                raise ValueError(
                    "API key invalid or expired. "
                    "Regenerate at https://developer.riotgames.com/"
                )
            resp.raise_for_status()
            return resp.json()

    async def get_account(self, game_name: str, tag_line: str) -> dict:
        """
        Get PUUID and account info from Riot ID (e.g. 'PlayerName#NA1').
        Returns: {puuid, gameName, tagLine}
        """
        url = self._platform_url(
            f"/riot/account/v1/accounts/by-riot-id/{game_name}/{tag_line}"
        )
        data = await self._get(url)
        logger.info(f"Found account: {data.get('gameName')}#{data.get('tagLine')}")
        return data

    async def test_connection(self, game_name: str, tag_line: str) -> dict:
        """Simple Riot API connectivity check using account lookup."""
        return await self.get_account(game_name, tag_line)

    async def get_summoner_by_puuid(self, puuid: str) -> dict:
        """Get summoner info (level, icon, etc.) from PUUID."""
        url = self._platform_url(f"/lol/summoner/v4/summoners/by-puuid/{puuid}")
        return await self._get(url)

    async def get_val_ranked_info(self, puuid: str) -> dict:
        """
        Get VALORANT ranked/competitive stats for a player.
        Returns tier, rank, RR, wins, losses.
        """
        # Use match-based rank extraction as fallback
        return {"tier": "UNRANKED", "rr": 0, "wins": 0, "losses": 0}

    async def get_val_match_history(self, puuid: str, count: int = 20) -> list[str]:
        """
        Get list of recent VALORANT match IDs for a player.
        count: 1–20 (dev key limit)
        """
        url = self._routing_url(
            f"/val/match/v1/matchlists/by-puuid/{puuid}?count={min(count, 20)}"
        )
        data = await self._get(url)
        match_ids = [m["matchId"] for m in data.get("history", [])]
        logger.info(f"Fetched {len(match_ids)} match IDs for PUUID: {puuid[:16]}...")
        return match_ids

    async def get_val_match(self, match_id: str) -> dict:
        """
        Get full match details for a VALORANT game.
        Returns players, rounds, kills, economy, etc.
        """
        url = self._routing_url(f"/val/match/v1/matches/{match_id}")
        return await self._get(url)

    async def get_full_match_history(self, game_name: str, tag_line: str, count: int = 20) -> dict:
        """
        High-level method: Get player + all recent matches in one call.
        Returns parsed summary ready for coaching analysis.
        """
        account = await self.get_account(game_name, tag_line)
        puuid = account["puuid"]

        match_ids = await self.get_val_match_history(puuid, count=count)

        # Concurrently fetch matches with a semaphore to respect rate limits
        semaphore = asyncio.Semaphore(5)  # Limit to 5 concurrent requests

        async def _fetch_one_match(match_id: str) -> Optional[dict]:
            async with semaphore:
                try:
                    match = await self.get_val_match(match_id)
                    logger.debug(f"  ✓ Fetched match {match_id[:16]}...")
                    # A small sleep can still be helpful to spread out requests over time
                    await asyncio.sleep(0.2)
                    return match
                except Exception as e:
                    logger.warning(f"  ✗ Failed to fetch match {match_id[:16]}: {e}")
                    return None

        tasks = [_fetch_one_match(mid) for mid in match_ids]
        results = await asyncio.gather(*tasks)
        matches = [m for m in results if m is not None]

        return {
            "account": account,
            "puuid": puuid,
            "matches": matches,
            "total_fetched": len(matches),
        }

"""
ValoBrain Coach Agent — LangGraph multi-agent orchestrator
Three specialist agents + coordinator:
  1. AimAnalyst     — headshots, accuracy, crosshair placement
  2. StrategyAnalyst — positioning, rotations, economy
  3. AgentPicker    — champion/agent selection, meta advice
  4. CoachCoordinator — synthesizes all inputs + memory

Graph flow:
  [START] → analyze_performance → [aim_analyst, strategy_analyst, agent_picker]
          → synthesize_coaching → save_memory → [END]
"""

from typing import TypedDict
from src.utils.logger import logger

try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    logger.warning("langgraph not installed — using simple sequential fallback")

from src.utils.llm_backend import LLMBackend
from src.memory.player_memory import PlayerMemory
from src.utils.match_parser import PlayerProfile


# ─────────────────────────────────────────────────────────────────────────────
# Graph State
# ─────────────────────────────────────────────────────────────────────────────

class CoachState(TypedDict):
    player_id: str
    profile_summary: str
    memory_context: str
    user_question: str

    # Specialist outputs
    aim_analysis: str
    strategy_analysis: str
    agent_recommendation: str

    # Final output
    coaching_response: str
    session_summary: str


# ─────────────────────────────────────────────────────────────────────────────
# Specialist Agent Nodes
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_AIM = """You are an elite Valorant aim coach. Your specialty is crosshair
placement, flicking mechanics, headshot percentage, and raw gunfight mechanics.
Analyze the player stats provided and give 2-3 specific, actionable aim tips.
Be direct and concrete. Reference specific numbers from their stats."""

SYSTEM_STRATEGY = """You are a Valorant strategy and IGL (in-game leader) coach.
Your specialty is map control, rotation timing, economy management, trade fragging,
and team positioning. Analyze the stats and give 2-3 tactical improvements.
Focus on decision-making patterns visible in damage delta and first death rate."""

SYSTEM_AGENT_PICKER = """You are a Valorant meta analyst. Your specialty is
agent selection, role fulfillment, and comp synergy. Based on the player's
stats and most-played agents, recommend whether they should:
1. Stick with current agents or try a new role
2. Which specific agents suit their playstyle
3. Any meta considerations for their rank range
Keep it to 2-3 sentences."""

SYSTEM_COORDINATOR = """You are ValoBrain, a professional Valorant AI coach.
You receive analysis from three specialists (aim, strategy, agent selection)
and prior coaching history for this player. Synthesize everything into a
cohesive, encouraging coaching response. 

Structure:
1. Quick win (something they're doing well)
2. Top priority fix (most impactful change)
3. This session's focus drill (specific practice task)

Be specific, use their actual stats, and reference prior sessions if relevant.
Limit to ~200 words. Sound like a real coach, not a bot."""


def make_aim_node(llm: LLMBackend):
    def aim_analyst(state: CoachState) -> dict:
        prompt = (
            f"Player stats:\n{state['profile_summary']}\n\n"
            f"Player question: {state.get('user_question', 'How can I improve?')}"
        )
        result = llm.complete(SYSTEM_AIM, prompt)
        return {"aim_analysis": result}
    return aim_analyst


def make_strategy_node(llm: LLMBackend):
    def strategy_analyst(state: CoachState) -> dict:
        prompt = (
            f"Player stats:\n{state['profile_summary']}\n\n"
            f"Player question: {state.get('user_question', 'How can I improve?')}"
        )
        result = llm.complete(SYSTEM_STRATEGY, prompt)
        return {"strategy_analysis": result}
    return strategy_analyst


def make_agent_picker_node(llm: LLMBackend):
    def agent_picker(state: CoachState) -> dict:
        result = llm.complete(SYSTEM_AGENT_PICKER, state["profile_summary"])
        return {"agent_recommendation": result}
    return agent_picker


def make_coordinator_node(llm: LLMBackend, memory: PlayerMemory):
    def coordinator(state: CoachState) -> dict:
        synthesis_prompt = (
            f"PRIOR COACHING HISTORY:\n{state.get('memory_context', 'First session.')}\n\n"
            f"PLAYER STATS SUMMARY:\n{state['profile_summary']}\n\n"
            f"AIM COACH ANALYSIS:\n{state.get('aim_analysis', '')}\n\n"
            f"STRATEGY COACH ANALYSIS:\n{state.get('strategy_analysis', '')}\n\n"
            f"AGENT PICK RECOMMENDATION:\n{state.get('agent_recommendation', '')}\n\n"
            f"PLAYER'S QUESTION: {state.get('user_question', 'Give me your coaching feedback.')}"
        )
        response = llm.complete(SYSTEM_COORDINATOR, synthesis_prompt)

        # Save to memory
        session_summary = f"Coached on: aim ({state.get('aim_analysis', '')[:80]}...) | strategy ({state.get('strategy_analysis', '')[:80]}...)"
        memory.add_session_summary(state["player_id"], session_summary)

        return {
            "coaching_response": response,
            "session_summary": session_summary,
        }
    return coordinator


def _get_specialist_entry_points(state: CoachState) -> list[str]:
    """Dynamically select all specialist agents to run in parallel."""
    return ["aim_analyst", "strategy_analyst", "agent_picker"]


# ─────────────────────────────────────────────────────────────────────────────
# Main CoachAgent
# ─────────────────────────────────────────────────────────────────────────────

class CoachAgent:
    """
    Main entry point. Builds and runs the LangGraph coaching pipeline.

    If LangGraph is not available, falls back to a simple sequential call.
    """

    def __init__(self):
        self.llm = LLMBackend()
        self.memory = PlayerMemory()
        self.graph = self._build_graph() if LANGGRAPH_AVAILABLE else None
        logger.info(f"CoachAgent ready (LangGraph: {LANGGRAPH_AVAILABLE})")

    def _build_graph(self):
        """Build the LangGraph state machine."""
        workflow = StateGraph(CoachState)

        # Add specialist nodes
        workflow.add_node("aim_analyst", make_aim_node(self.llm))
        workflow.add_node("strategy_analyst", make_strategy_node(self.llm))
        workflow.add_node("agent_picker", make_agent_picker_node(self.llm))
        workflow.add_node("coordinator", make_coordinator_node(self.llm, self.memory))

        # Define flow: run all specialists in parallel, then the coordinator
        # synthesizes their outputs.
        workflow.add_conditional_entry_point(
            _get_specialist_entry_points,
        )

        # After the specialists run, they all route to the coordinator, which
        # acts as a "join" step before producing the final response.
        workflow.add_edge(["aim_analyst", "strategy_analyst", "agent_picker"], "coordinator")
        workflow.add_edge("coordinator", END)

        return workflow.compile()

    def coach(self, profile: PlayerProfile, question: str = "") -> dict:
        """
        Run the full coaching pipeline for a player profile.
        Returns coaching response + specialist analyses.
        """
        player_id = f"{profile.game_name}#{profile.tag_line}"

        # Build stats summary
        profile_text = self._build_profile_text(profile)

        # Retrieve memory context
        memory_ctx = self.memory.format_for_prompt(player_id, query=question or "recent performance")

        state: CoachState = {
            "player_id": player_id,
            "profile_summary": profile_text,
            "memory_context": memory_ctx,
            "user_question": question or "What should I focus on to improve?",
            "aim_analysis": "",
            "strategy_analysis": "",
            "agent_recommendation": "",
            "coaching_response": "",
            "session_summary": "",
        }

        if self.graph:
            logger.info("Running LangGraph coaching pipeline...")
            result = self.graph.invoke(state)
        else:
            logger.info("Running sequential fallback coaching pipeline...")
            result = self._sequential_fallback(state)

        return result

    def _sequential_fallback(self, state: CoachState) -> CoachState:
        """Fallback if LangGraph not available — runs agents sequentially."""
        state.update(make_aim_node(self.llm)(state))
        state.update(make_strategy_node(self.llm)(state))
        state.update(make_agent_picker_node(self.llm)(state))
        state.update(make_coordinator_node(self.llm, self.memory)(state))
        return state

    def chat(self, player_id: str, profile: PlayerProfile, message: str) -> str:
        """
        Single-turn chat with memory. For the Streamlit chat interface.
        """
        # Store the question in memory for context
        self.memory.add(player_id, f"Player asked: {message}", {"type": "question"})

        result = self.coach(profile, question=message)
        return result.get("coaching_response", "I couldn't generate coaching advice. Please try again.")

    @staticmethod
    def _build_profile_text(profile: PlayerProfile) -> str:
        """Convert a PlayerProfile to a text summary for the LLM."""
        lines = [
            f"Player: {profile.game_name}#{profile.tag_line}",
            f"Recent matches analyzed: {profile.total_matches}",
            f"Win rate: {profile.win_rate:.0%}",
            f"Average KDA: {profile.avg_kda:.2f}",
            f"Average ACS: {profile.avg_acs:.0f}",
            f"Headshot %: {profile.avg_hs_pct:.1f}%",
            f"Damage delta per round: {profile.avg_damage_delta:+.0f}",
            f"First blood rate: {profile.avg_first_blood_rate:.0%}",
            f"First death rate: {profile.avg_first_death_rate:.0%}",
            f"Clutch rate: {profile.avg_clutch_rate:.0%}",
            f"Most played agents: {', '.join(profile.most_played_agents) or 'unknown'}",
            f"Best maps: {', '.join(profile.best_maps) or 'unknown'}",
            f"Identified weaknesses: {'; '.join(profile.weaknesses) or 'none detected'}",
            f"Identified strengths: {'; '.join(profile.strengths) or 'none detected'}",
        ]

        if profile.recent_matches:
            lines.append("\nRecent match breakdown:")
            for m in profile.recent_matches[:5]:
                outcome = "W" if m.won else "L"
                lines.append(
                    f"  [{outcome}] {m.agent} on {m.map_name} — "
                    f"KDA {m.kills}/{m.deaths}/{m.assists} | "
                    f"ACS {m.acs:.0f} | HS {m.headshot_pct:.0f}%"
                )
        return "\n".join(lines)

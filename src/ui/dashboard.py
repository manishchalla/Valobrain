"""
ValoBrain — Streamlit Dashboard
Run with: streamlit run src/ui/dashboard.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import asyncio
import streamlit as st
import pandas as pd
import plotly.express as px
from dotenv import load_dotenv

load_dotenv()

from src.api.henrik_client import HenrikClient
from src.api.riot_client import RiotClient
from src.utils.match_parser import parse_henrik_match, aggregate_profile
from src.agents.coach_agent import CoachAgent
from src.memory.player_memory import PlayerMemory

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ValoBrain — AI Valorant Coach",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1a1a2e;
        border-radius: 12px;
        padding: 16px 20px;
        border: 1px solid #e74c3c22;
    }
    .agent-badge {
        background: #e74c3c22;
        border: 1px solid #e74c3c55;
        border-radius: 8px;
        padding: 4px 12px;
        font-size: 13px;
        display: inline-block;
        margin: 3px;
        color: #ff6b6b;
    }
    .win { color: #2ecc71; }
    .loss { color: #e74c3c; }
    .coach-response {
        background: #0f3460;
        border-left: 3px solid #e94560;
        padding: 16px;
        border-radius: 8px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)


# ─── Helper: run async ──────────────────────────────────────────────────────
def run_async(coro):
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, coro)
                return future.result()
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ─── Session State ───────────────────────────────────────────────────────────
if "profile" not in st.session_state:
    st.session_state.profile = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "coach" not in st.session_state:
    st.session_state.coach = CoachAgent()
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False


# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/f/fc/Valorant_logo_-_pink_color_version.svg", width=180)
    st.title("ValoBrain 🧠")
    st.caption("AI-powered Valorant coaching")
    st.divider()

    st.subheader("🎮 Player Lookup")
    game_name = st.text_input("Riot ID", placeholder="PlayerName", value="")
    tag_line = st.text_input("Tag", placeholder="NA1", value="NA1")
    match_count = st.slider("Matches to analyze", 5, 20, 10)

    region_options = {
        "NA": {"henrik": "na", "riot": "na1"},
        "EU": {"henrik": "eu", "riot": "euw1"},
        "AP": {"henrik": "ap", "riot": "ap"},
        "KR": {"henrik": "kr", "riot": "kr"},
        "BR": {"henrik": "br", "riot": "br1"},
    }
    region_label = st.selectbox("Region", list(region_options.keys()))
    region = region_options[region_label]["henrik"]
    riot_region = region_options[region_label]["riot"]

    analyze_btn = st.button("🔍 Analyze Player", type="primary", width='stretch')

    st.divider()
    st.subheader("⚙️ Backend")
    backend = os.getenv("LLM_BACKEND", "groq")
    model   = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant") if backend == "groq" else os.getenv("OLLAMA_MODEL", "mistral")
    riot_key = os.getenv("RIOT_API_KEY", "")
    riot_enabled = bool(riot_key and not riot_key.startswith("RGAPI-xxx"))

    st.info(f"LLM: **{backend.upper()}**\nModel: `{model}`\n\nChange in `.env` file")

    if backend == "groq":
        groq_key = os.getenv("GROQ_API_KEY", "")
        if groq_key and not groq_key.startswith("gsk_your"):
            st.success("✅ Groq API key found")
        else:
            st.warning("⚠️ Set GROQ_API_KEY in .env\nFree key: [console.groq.com](https://console.groq.com/keys)")
    elif backend == "ollama":
        st.caption("Make sure Ollama is running:\n```\nollama serve\nollama pull mistral\n```")

    if riot_enabled:
        st.success("✅ Riot API key found")
    else:
        st.warning("⚠️ Riot API key not configured. Henrik will be used as fallback.")

    st.divider()
    st.caption("Get free API key:\n[developer.riotgames.com](https://developer.riotgames.com/)")


# ─── Main Content ─────────────────────────────────────────────────────────────
st.title("🎮 ValoBrain — AI Valorant Coach")

# ── Analyze player ────────────────────────────────────────────────────────────
if analyze_btn and game_name:
    with st.spinner(f"Fetching matches for **{game_name}#{tag_line}**..."):
        try:
            parsed = []
            source = "Henrik"
            puuid = "unknown"
            if riot_enabled:
                client = RiotClient(region=riot_region)
                try:
                    account = run_async(client.get_account(game_name, tag_line))
                    puuid = account.get("puuid", "unknown")
                    st.success("✅ Riot API connected and account lookup succeeded.")

                    history = run_async(
                        client.get_full_match_history(game_name, tag_line, count=match_count)
                    )
                    puuid = history.get("puuid", puuid)
                    matches_raw = history.get("matches", [])
                    source = "Riot"
                    if matches_raw:
                        st.success("✅ Riot API returned live match data")
                    else:
                        st.warning("⚠️ Riot API connected but returned no matches")
                except Exception as e:
                    inner = getattr(e, 'last_attempt', None)
                    if inner is not None:
                        inner_exc = getattr(inner, 'exception', None)
                        inner = inner_exc() if callable(inner_exc) else e
                    else:
                        inner = getattr(e, '__cause__', None) or getattr(e, '__context__', None) or e
                    msg = str(inner).lower()
                    if "403" in msg or "invalid" in msg or "expired" in msg:
                        st.error("❌ Riot API key invalid or expired. Regenerate at developer.riotgames.com")
                        raise
                    if "429" in msg or "rate limit" in msg or "too many" in msg:
                        st.warning("⚠️ Riot API rate limit reached. Falling back to Henrik.")
                    elif "404" in msg or "not found" in msg:
                        st.warning("⚠️ Riot account not found. Check player name and tag.")
                    else:
                        st.warning(f"⚠️ Riot API request failed: {inner}. Falling back to Henrik.")
                    riot_enabled = False
                    client = HenrikClient()
                    matches_raw = run_async(
                        client.get_matches(game_name, tag_line, region=region, count=match_count)
                    )
                    try:
                        profile_raw = run_async(client.get_profile(game_name, tag_line))
                        puuid = profile_raw.get("puuid", "unknown")
                    except Exception:
                        puuid = "unknown"
            else:
                client = HenrikClient()
                matches_raw = run_async(
                    client.get_matches(game_name, tag_line, region=region, count=match_count)
                )
                try:
                    profile_raw = run_async(client.get_profile(game_name, tag_line))
                    puuid = profile_raw.get("puuid", "unknown")
                except Exception:
                    puuid = "unknown"

            for m in matches_raw:
                all_players = m.get("players", {}).get("all_players", [])
                player_data = next(
                    (p for p in all_players
                     if p.get("name", "").lower() == game_name.lower()),
                    all_players[0] if all_players else {}
                )
                if player_data:
                    puuid = player_data.get("puuid", puuid)
                    stats = parse_henrik_match(m, target_puuid=puuid)
                    if stats:
                        parsed.append(stats)

            if parsed:
                profile = aggregate_profile(parsed, game_name, tag_line, puuid)
                st.session_state.profile = profile
                st.session_state.analyzed = True
                st.success(f"✅ Analyzed {len(parsed)} matches for **{game_name}#{tag_line}** using {source} data")
            else:
                st.warning("No matches parsed. This may be a private profile or API issue.")

        except Exception as e:
            inner = getattr(e, 'last_attempt', None)
            if inner is not None:
                    inner_exc = getattr(inner, 'exception', None)
                    inner = inner_exc() if callable(inner_exc) else e
            else:
                inner = getattr(e, '__cause__', None) or getattr(e, '__context__', None) or e
            msg = str(inner).lower()
            if "403" in msg or "invalid" in msg or "expired" in msg:
                st.error("❌ Riot API key invalid or expired. Regenerate at developer.riotgames.com")
            else:
                st.error(f"❌ Error: {inner}")
                st.info("💡 Make sure your Riot ID and Tag are correct. Example: **TenZ#NA1**")

elif analyze_btn:
    st.warning("Please enter a Riot ID above.")


# ── Demo mode with sample data ────────────────────────────────────────────────
if not st.session_state.analyzed:
    st.info("👆 Enter a Riot ID in the sidebar to analyze real match data, or load sample data below.")

    col1, _ = st.columns([1, 3])
    with col1:
        if st.button("📊 Load Demo Data", width='stretch'):
            from src.utils.match_parser import PlayerMatchStats
            import random
            random.seed(42)

            demo_agents = ["Jett", "Reyna", "Omen", "Sage", "Killjoy", "Sova"]
            demo_maps = ["Ascent", "Bind", "Haven", "Split", "Icebox", "Breeze"]
            demo_matches = []
            for i in range(15):
                k = random.randint(5, 28)
                d = random.randint(8, 22)
                a = random.randint(2, 10)
                hs = random.uniform(10, 35)
                demo_matches.append(PlayerMatchStats(
                    match_id=f"demo-{i}",
                    puuid="demo-puuid",
                    game_name="DemoPlayer",
                    tag_line="NA1",
                    agent=random.choice(demo_agents),
                    map_name=random.choice(demo_maps),
                    mode="Competitive",
                    won=random.random() > 0.45,
                    rounds_played=random.randint(16, 30),
                    kills=k, deaths=d, assists=a,
                    kda=round((k + a * 0.5) / max(d, 1), 2),
                    acs=round(random.uniform(150, 320), 0),
                    damage_dealt=k * 130 + random.randint(-500, 500),
                    damage_received=d * 120 + random.randint(-300, 300),
                    damage_delta=round(random.uniform(-40, 60), 1),
                    headshot_pct=round(hs, 1),
                    headshots=int(k * hs / 100),
                ))
            st.session_state.profile = aggregate_profile(demo_matches, "DemoPlayer", "NA1", "demo-puuid")
            st.session_state.analyzed = True
            st.rerun()


# ── Show profile dashboard ────────────────────────────────────────────────────
if st.session_state.profile:
    profile = st.session_state.profile
    player_id = f"{profile.game_name}#{profile.tag_line}"

    st.divider()
    st.header(f"📊 {player_id} — Performance Dashboard")

    # ── Top Metrics ────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Win Rate", f"{profile.win_rate:.0%}",
              delta="Above avg" if profile.win_rate > 0.5 else "Below avg")
    c2.metric("Avg KDA", f"{profile.avg_kda:.2f}")
    c3.metric("Avg ACS", f"{profile.avg_acs:.0f}")
    c4.metric("HS %", f"{profile.avg_hs_pct:.1f}%",
              delta="+Good" if profile.avg_hs_pct > 20 else "-Low")
    c5.metric("Dmg Delta", f"{profile.avg_damage_delta:+.0f}/round")

    st.divider()

    # ── Charts ─────────────────────────────────────────────────────────────
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("📈 Match KDA Trend")
        if profile.recent_matches:
            df = pd.DataFrame([{
                "Match": i + 1,
                "KDA": m.kda,
                "Won": "Win" if m.won else "Loss",
                "Agent": m.agent,
                "Map": m.map_name,
            } for i, m in enumerate(reversed(profile.recent_matches))])

            fig = px.line(df, x="Match", y="KDA", color="Won",
                          color_discrete_map={"Win": "#2ecc71", "Loss": "#e74c3c"},
                          markers=True,
                          hover_data=["Agent", "Map"],
                          title="KDA per Match (oldest → newest)")
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.1)")
            st.plotly_chart(fig, width='stretch')

    with col_right:
        st.subheader("🎯 Agent Performance")
        if profile.recent_matches:
            agent_data = {}
            for m in profile.recent_matches:
                if m.agent not in agent_data:
                    agent_data[m.agent] = {"acs": [], "hs": [], "games": 0, "wins": 0}
                agent_data[m.agent]["acs"].append(m.acs)
                agent_data[m.agent]["hs"].append(m.headshot_pct)
                agent_data[m.agent]["games"] += 1
                if m.won:
                    agent_data[m.agent]["wins"] += 1

            agent_df = pd.DataFrame([{
                "Agent": agent,
                "Avg ACS": sum(v["acs"]) / len(v["acs"]),
                "HS%": sum(v["hs"]) / len(v["hs"]),
                "Win Rate": v["wins"] / v["games"],
                "Games": v["games"],
            } for agent, v in agent_data.items()])

            fig2 = px.bar(agent_df.sort_values("Avg ACS", ascending=True),
                          x="Avg ACS", y="Agent", orientation="h",
                          color="Win Rate", color_continuous_scale="RdYlGn",
                          hover_data=["HS%", "Games"],
                          title="ACS by Agent (colored by Win Rate)")
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.1)")
            st.plotly_chart(fig2, width='stretch')

    # ── Weaknesses / Strengths ──────────────────────────────────────────────
    col_w, col_s = st.columns(2)
    with col_w:
        st.subheader("⚠️ Areas to Improve")
        if profile.weaknesses:
            for w in profile.weaknesses:
                st.markdown(f"🔴 {w}")
        else:
            st.success("No major weaknesses detected!")

    with col_s:
        st.subheader("✅ Your Strengths")
        if profile.strengths:
            for s in profile.strengths:
                st.markdown(f"🟢 {s}")
        else:
            st.info("Keep grinding — strengths will emerge!")

    st.divider()

    # ── AI Coaching Chat ────────────────────────────────────────────────────
    st.header("🤖 AI Coach — Ask Anything")
    st.caption("Your coach remembers previous sessions and adapts advice to your playstyle.")

    # Quick question buttons
    st.write("**Quick questions:**")
    qcol1, qcol2, qcol3, qcol4 = st.columns(4)
    quick_q = None
    if qcol1.button("🎯 Improve my aim"):
        quick_q = "How can I improve my headshot percentage and aim consistency?"
    if qcol2.button("🗺️ Map strategy"):
        quick_q = "What strategic adjustments should I make based on my recent games?"
    if qcol3.button("🧑 Best agent for me"):
        quick_q = "Which agents should I be playing based on my stats and playstyle?"
    if qcol4.button("💰 Economy tips"):
        quick_q = "How can I improve my economy management and buying decisions?"

    # Chat input
    user_input = st.chat_input("Ask your coach anything...") or quick_q

    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # Handle new message
    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.write(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing your matches and generating coaching..."):
                try:
                    coach = st.session_state.coach
                    response = coach.chat(player_id, profile, user_input)
                    st.write(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                except Exception as e:
                    err_msg = f"Coaching error: {e}\n\nCheck that your LLM backend is running."
                    st.error(err_msg)

    # ── Memory Panel ────────────────────────────────────────────────────────
    with st.expander("🧠 Coaching Memory (what the AI knows about you)"):
        memory = PlayerMemory()
        all_memories = memory.get_all(player_id)
        if all_memories:
            for i, m in enumerate(all_memories[-10:], 1):
                st.markdown(f"**{i}.** {m}")
        else:
            st.info("No memories yet — start a coaching session above!")

    # ── Match Table ─────────────────────────────────────────────────────────
    with st.expander("📋 Raw Match Data"):
        if profile.recent_matches:
            rows = []
            for m in profile.recent_matches:
                rows.append({
                    "Result": "✅ Win" if m.won else "❌ Loss",
                    "Agent": m.agent,
                    "Map": m.map_name,
                    "K": m.kills,
                    "D": m.deaths,
                    "A": m.assists,
                    "KDA": m.kda,
                    "ACS": round(m.acs),
                    "HS%": f"{m.headshot_pct:.1f}%",
                    "Dmg Δ": f"{m.damage_delta:+.0f}",
                })
            st.dataframe(pd.DataFrame(rows), width='stretch')

else:
    # Landing page
    st.markdown("""
    ## Welcome to ValoBrain 🎮

    **How it works:**
    1. Enter your Riot ID in the sidebar (e.g. `TenZ` / `NA1`)
    2. Click **Analyze Player** to fetch your real match history
    3. Get AI coaching powered by fine-tuned Mistral-7B + LangGraph agents

    **What makes it special:**
    - 🧠 **Persistent memory** — the coach remembers your weaknesses across sessions
    - 🤖 **Multi-agent** — 3 specialist AI agents (aim, strategy, agent pick) + coordinator
    - 📊 **Real Riot data** — live match history from the official API
    - 🔒 **Privacy-first** — all data stays local (Ollama backend)

    ---
    *Built with: QLoRA · Unsloth · LangGraph · mem0 · Qdrant · Riot Games API*
    """)

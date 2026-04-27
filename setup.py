#!/usr/bin/env python3
"""
ValoBrain Setup Script
Run this once after unzipping: python setup.py

It will:
1. Create the virtual environment
2. Install dependencies
3. Copy .env.example → .env
4. Check if Ollama is installed
5. Print next steps
"""

import subprocess
import sys
import os
import shutil
from pathlib import Path

GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def p(color, msg): print(f"{color}{msg}{RESET}")
def ok(msg):   p(GREEN,  f"  ✅ {msg}")
def warn(msg): p(YELLOW, f"  ⚠️  {msg}")
def err(msg):  p(RED,    f"  ❌ {msg}")
def info(msg): p(CYAN,   f"  ℹ️  {msg}")
def step(msg): p(BOLD,   f"\n{'─'*50}\n{msg}")


def check_python():
    step("1. Checking Python version...")
    v = sys.version_info
    if v.major == 3 and v.minor >= 10:
        ok(f"Python {v.major}.{v.minor}.{v.micro} ✓")
    else:
        err(f"Python 3.10+ required. You have {v.major}.{v.minor}")
        err("Download from https://python.org")
        sys.exit(1)


def create_venv():
    step("2. Creating virtual environment...")
    if Path("venv").exists():
        warn("venv already exists, skipping creation")
        return
    subprocess.run([sys.executable, "-m", "venv", "venv"], check=True)
    ok("Virtual environment created")


def get_pip():
    """Return path to pip inside venv."""
    if os.name == "nt":
        return str(Path("venv/Scripts/pip.exe"))
    return str(Path("venv/bin/pip"))


def get_python():
    if os.name == "nt":
        return str(Path("venv/Scripts/python.exe"))
    return str(Path("venv/bin/python"))


def install_deps():
    step("3. Installing dependencies (this takes 2–5 minutes)...")
    pip = get_pip()
    result = subprocess.run(
        [pip, "install", "-r", "requirements.txt", "--quiet"],
        capture_output=False
    )
    if result.returncode == 0:
        ok("All dependencies installed")
    else:
        err("Some packages failed. Try manually: pip install -r requirements.txt")


def setup_env():
    step("4. Setting up .env file...")
    if Path(".env").exists():
        warn(".env already exists, skipping copy")
    else:
        shutil.copy(".env.example", ".env")
        ok(".env created from .env.example")
    info("Open .env and add your RIOT_API_KEY")
    info("Get free key at: https://developer.riotgames.com/")


def check_ollama():
    step("5. Checking Ollama (local LLM backend)...")
    if shutil.which("ollama"):
        ok("Ollama is installed")
        info("Make sure to run:  ollama pull mistral")
    else:
        warn("Ollama not found (optional but recommended for free local inference)")
        info("Install from: https://ollama.com/download")
        info("After install: ollama pull mistral")


def check_docker():
    step("6. Checking Docker (optional — for Qdrant vector DB)...")
    if shutil.which("docker"):
        ok("Docker is installed")
        info("To start Qdrant:  docker run -d -p 6333:6333 qdrant/qdrant")
        info("Or set QDRANT_IN_MEMORY=true in .env to skip Docker entirely")
    else:
        warn("Docker not found — using in-memory Qdrant (already set in .env)")
        info("QDRANT_IN_MEMORY=true is the default, no action needed")


def run_tests():
    step("7. Running basic tests to verify setup...")
    python = get_python()
    result = subprocess.run(
        [python, "-m", "pytest", "tests/test_core.py", "-v", "--tb=short"],
        capture_output=False
    )
    if result.returncode == 0:
        ok("All tests passed!")
    else:
        warn("Some tests failed — this may be OK if optional packages aren't installed")


def print_next_steps():
    step("🚀 Setup Complete! Next Steps:")
    print(f"""
{CYAN}── Step 1: Activate your virtual environment ──────────────{RESET}
  {GREEN}Windows:{RESET}  venv\\Scripts\\activate
  {GREEN}Mac/Linux:{RESET} source venv/bin/activate

{CYAN}── Step 2: Add your Riot API key ───────────────────────────{RESET}
  Edit {YELLOW}.env{RESET} and set:
    RIOT_API_KEY=RGAPI-your-key-here
  
  Get free key at: {CYAN}https://developer.riotgames.com/{RESET}

{CYAN}── Step 3: Start Ollama (free local AI) ────────────────────{RESET}
  {GREEN}# Install from https://ollama.com/download, then:{RESET}
  ollama serve
  ollama pull mistral

{CYAN}── Step 4: Run the app! ────────────────────────────────────{RESET}
  
  {BOLD}Option A — Full dashboard (recommended):{RESET}
    streamlit run src/ui/dashboard.py
    → Opens at http://localhost:8501
  
  {BOLD}Option B — CLI coach:{RESET}
    python scripts/fetch_matches.py --player "YourName#NA1"
  
  {BOLD}Option C — Demo mode (no API key needed):{RESET}
    streamlit run src/ui/dashboard.py
    → Click "Load Demo Data" button in the app

{CYAN}── Fine-tuning (GPU only) ──────────────────────────────────{RESET}
  python scripts/generate_training_data.py --players "YourName#NA1"
  python scripts/finetune.py --epochs 3

{GREEN}{'─'*55}{RESET}
{BOLD}GitHub Portfolio Tip:{RESET} 
  Push this to GitHub, add screenshots to README,
  and mention these in interviews:
  • QLoRA fine-tuning with Unsloth (2-5x faster than LoRA)
  • LangGraph multi-agent orchestration  
  • mem0 persistent cross-session player memory
  • Live Riot Games API integration
  • Qdrant vector database for semantic match retrieval
{GREEN}{'─'*55}{RESET}
""")


if __name__ == "__main__":
    p(BOLD + CYAN, """
╔══════════════════════════════════════════╗
║   ValoBrain — AI Valorant Coach Setup    ║
║   github.com/your-username/valobrain     ║
╚══════════════════════════════════════════╝
""")
    check_python()
    create_venv()
    install_deps()
    setup_env()
    check_ollama()
    check_docker()
    run_tests()
    print_next_steps()

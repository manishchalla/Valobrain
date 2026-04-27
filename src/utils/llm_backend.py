"""
LLM Backend
Unified interface supporting Groq (free), OpenAI, Ollama (local), and fine-tuned models.

Priority order for free usage:
  1. groq     → llama-3.1-8b-instant / mixtral-8x7b — FREE, very fast
  2. ollama   → local Mistral via Ollama (free, CPU, slower)
  3. openai   → GPT-4o-mini (paid, ~$0.01/session)
  4. finetuned → your QLoRA model (requires GPU)

Set LLM_BACKEND=groq in .env and add GROQ_API_KEY.
Free Groq key: https://console.groq.com/keys
"""

import os
from src.utils.logger import logger


class LLMBackend:
    """
    Unified LLM interface — swap backends via LLM_BACKEND in .env.

    Usage:
        llm = LLMBackend()
        response = llm.complete("You are a Valorant coach...", "How do I improve my aim?")
    """

    def __init__(self):
        self.backend = os.getenv("LLM_BACKEND", "groq").lower()
        self._client = None
        self._model  = None
        logger.info(f"LLM backend: {self.backend}")

    # ── Public ────────────────────────────────────────────────────────────────

    def complete(self, system_prompt: str, user_message: str, temperature: float = 0.7) -> str:
        """Single completion — returns response string."""
        try:
            if self.backend == "groq":
                return self._complete_groq(system_prompt, user_message, temperature)
            elif self.backend == "ollama":
                return self._complete_ollama(system_prompt, user_message, temperature)
            elif self.backend == "openai":
                return self._complete_openai(system_prompt, user_message, temperature)
            elif self.backend == "finetuned":
                return self._complete_finetuned(system_prompt, user_message, temperature)
            else:
                raise ValueError(
                    f"Unknown LLM_BACKEND='{self.backend}'. "
                    "Valid options: groq | ollama | openai | finetuned"
                )
        except Exception as e:
            logger.error(f"LLM backend '{self.backend}' failed: {e}")
            # Auto-fallback chain: groq → ollama → stub
            if self.backend != "ollama":
                logger.warning("Falling back to Ollama...")
                try:
                    return self._complete_ollama(system_prompt, user_message, temperature)
                except Exception:
                    pass
            return (
                "I couldn't connect to the AI backend. "
                "Check your .env settings and make sure Ollama is running "
                "(ollama serve) or your GROQ_API_KEY is set."
            )

    def is_available(self) -> bool:
        """Quick connectivity check for the selected backend."""
        try:
            if self.backend == "groq":
                return bool(os.getenv("GROQ_API_KEY", "").strip())
            elif self.backend == "openai":
                return bool(os.getenv("OPENAI_API_KEY", "").strip())
            elif self.backend == "ollama":
                import httpx
                base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
                r = httpx.get(f"{base}/api/tags", timeout=3.0)
                return r.status_code == 200
            return True
        except Exception:
            return False

    # ── Groq (free, fast) ─────────────────────────────────────────────────────

    def _complete_groq(self, system: str, user: str, temp: float) -> str:
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Get a free key at https://console.groq.com/keys "
                "and add it to your .env file."
            )

        # groq SDK is the cleanest, but we also support raw httpx so no extra install needed
        try:
            from groq import Groq
            if self._client is None:
                self._client = Groq(api_key=api_key)
                self._model  = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
                logger.info(f"Groq client ready — model: {self._model}")

            resp = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                temperature=temp,
                max_tokens=800,
            )
            return resp.choices[0].message.content

        except ImportError:
            # Fallback: call Groq REST API directly via httpx (no SDK needed)
            return self._complete_groq_httpx(system, user, temp, api_key)

    def _complete_groq_httpx(self, system: str, user: str, temp: float, api_key: str) -> str:
        """Direct Groq REST call — works even without the groq SDK installed."""
        import httpx
        import json
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            "temperature": temp,
            "max_tokens": 800,
        }
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        resp = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers=headers,
            content=json.dumps(payload),
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    # ── Ollama (local, free, CPU-friendly) ────────────────────────────────────

    def _complete_ollama(self, system: str, user: str, temp: float) -> str:
        try:
            import ollama as _ollama
        except ImportError:
            raise RuntimeError("ollama package not installed. Run: pip install ollama")

        if self._client is None or self.backend != "ollama":
            self._client = _ollama
            self._model  = os.getenv("OLLAMA_MODEL", "mistral")

        try:
            resp = self._client.chat(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user",   "content": user},
                ],
                options={"temperature": temp},
            )
            return resp["message"]["content"]
        except Exception as e:
            if "not found" in str(e).lower() or "model" in str(e).lower():
                logger.warning(f"Model '{self._model}' not pulled. Run: ollama pull {self._model}")
            raise

    # ── OpenAI ────────────────────────────────────────────────────────────────

    def _complete_openai(self, system: str, user: str, temp: float) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise RuntimeError("openai not installed. Run: pip install openai")

        if self._client is None:
            self._client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self._model  = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

        resp = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ],
            temperature=temp,
            max_tokens=800,
        )
        return resp.choices[0].message.content

    # ── Fine-tuned (local GPU) ────────────────────────────────────────────────

    def _complete_finetuned(self, system: str, user: str, temp: float) -> str:
        model_path = os.getenv("FINE_TUNED_MODEL_PATH", "./data/models/valobrain-coach")
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
        except ImportError:
            raise RuntimeError("transformers not installed. Run: pip install transformers torch")

        if self._client is None:
            logger.info(f"Loading fine-tuned model from {model_path}...")
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto",
            )
            self._client = (model, tokenizer)

        model, tokenizer = self._client
        prompt = f"[INST] {system}\n\n{user} [/INST]"
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=500, temperature=temp, do_sample=True)
        return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

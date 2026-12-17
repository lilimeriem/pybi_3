"""Minimal Ollama connectivity layer (Phase 1). Chat/generation arrives in Phase 6."""
import requests
from config import CANDIDATE_OLLAMA_URLS

def check(base_url: str, model: str, timeout: float = 2.0) -> dict:
    """Return {'status': connected|model_unavailable|disconnected|wrong_service, 'message', 'models'}.
    Never raises: PyBI must keep working when Ollama is off."""
    base = base_url.rstrip("/")
    try:
        r = requests.get(f"{base}/api/tags", timeout=timeout)
    except requests.RequestException:
        return {"status": "disconnected", "models": [],
                "message": f"Nothing answered at {base}. Start Ollama (run `ollama serve` or open the Ollama app)."}
    try:
        models = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return {"status": "wrong_service", "models": [],
                "message": f"{base} responded but is not the Ollama API (a web app such as Streamlit may be using this port)."}
    if not any(m == model or m.split(":")[0] == model for m in models):
        return {"status": "model_unavailable", "models": models,
                "message": f"Ollama is running but '{model}' is not installed. Run `ollama pull {model}`."}
    return {"status": "connected", "models": models, "message": f"Connected. '{model}' is available."}

def probe_candidates(model: str) -> dict:
    """Test every candidate address (11434 and 8501) and report each result."""
    return {url: check(url, model) for url in CANDIDATE_OLLAMA_URLS}

def chat(base_url: str, model: str, messages: list[dict], timeout: float = 120.0, options: dict | None = None, response_format: str | None = None) -> str:
    """Send a local Ollama chat request. Raises a short, actionable ValueError on failure."""
    base = (base_url or "").rstrip("/")
    if not base or not model: raise ValueError("Set an Ollama URL and model in Settings first.")
    try:
        payload = {"model": model, "messages": messages, "stream": False}
        if options:
            payload["options"] = options
        if response_format:
            payload["format"] = response_format
        response = requests.post(f"{base}/api/chat", json=payload, timeout=timeout)
        response.raise_for_status()
        body = response.json()
        answer = body.get("message", {}).get("content")
        if not isinstance(answer, str) or not answer.strip(): raise ValueError("Ollama returned an empty response.")
        return answer.strip()
    except requests.Timeout as exc: raise ValueError("Ollama did not respond before the timeout. Try a smaller model or a longer wait.") from exc
    except requests.RequestException as exc: raise ValueError(f"Could not reach Ollama: {exc}") from exc
    except (ValueError, TypeError, KeyError) as exc:
        if isinstance(exc, ValueError) and str(exc).startswith("Ollama returned"): raise
        raise ValueError("Ollama returned an invalid chat response.") from exc

import csv
import json
import os
import re
import socket
import unicodedata
import urllib.request
import urllib.error
from datetime import date, datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:e2b")
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
DRCT_URL = "https://sandbox-api.drct.aero/offers_search"
AIRPORTS_FILE = Path(__file__).resolve().parent / "airports.csv"

GEMINI_API_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_DEFAULT_MODEL = "gemini-flash-latest"
GEMINI_OPENAI_CHAT_URL = f"{GEMINI_API_BASE_URL}/openai/chat/completions"
GROQ_OPENAI_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

_GEMINI_DISCOVERED_MODELS_CACHE = {}


class LLMAPIError(Exception):
    """Structured, secret-safe exception for LLM HTTP/transport failures."""

    def __init__(self, provider, model, status_code=None, error_status="", safe_message=""):
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.error_status = error_status or ""
        self.safe_message = safe_message or "LLM request failed."
        code_part = f"HTTP {status_code}" if status_code else "Connection error"
        status_part = f" ({self.error_status})" if self.error_status else ""
        super().__init__(f"{provider} {code_part}{status_part}: {self.safe_message}")


def _redact_secret_text(text, secret_value=None):
    """Remove any API keys, bearer tokens, or key query params from diagnostic text."""
    cleaned = str(text or "")
    if secret_value:
        cleaned = cleaned.replace(str(secret_value), "[REDACTED]")
    cleaned = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "[REDACTED_KEY]", cleaned)
    cleaned = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"(?i)([?&]key=)[^&\s]+", r"\1[REDACTED]", cleaned)
    cleaned = re.sub(r"\b(?:sk|gsk)_[0-9A-Za-z_\-]{8,}", "[REDACTED_KEY]", cleaned)
    return cleaned.strip()


def _parse_http_error_body(http_error, secret_value=None):
    """Extract (error_status, safe_message) from a urllib HTTPError without leaking secrets."""
    raw = ""
    try:
        raw = http_error.read().decode("utf-8", errors="replace")
    except Exception:
        raw = ""

    error_status = ""
    message = ""
    if raw:
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed:
                parsed = parsed[0]
            if isinstance(parsed, dict):
                err_obj = parsed.get("error") if isinstance(parsed.get("error"), dict) else parsed
                error_status = str(err_obj.get("status") or err_obj.get("type") or "")
                message = str(err_obj.get("message") or "")
        except json.JSONDecodeError:
            message = raw[:240]

    if not message:
        message = str(getattr(http_error, "reason", "") or f"HTTP {http_error.code}")

    return _redact_secret_text(error_status, secret_value)[:60], _redact_secret_text(message, secret_value)[:260]


class FlightSearchError(Exception):
    """Base structured exception for flight search failures."""

    def __init__(self, message, category="unknown", details=None):
        super().__init__(message)
        self.category = category
        self.details = details or ""


class MissingAPIKeyError(FlightSearchError, ValueError):
    """Raised when DRCT_API_KEY is missing from the environment."""

    def __init__(
        self,
        message=(
            "DRCT_API_KEY is not configured. Locally, add it to .env; "
            "on Streamlit Cloud, add DRCT_API_KEY in App Settings -> Secrets."
        ),
    ):
        FlightSearchError.__init__(self, message, category="auth_missing")


class NetworkResolutionError(FlightSearchError):
    """Raised when DNS resolution fails for the flight API host."""

    def __init__(self, message, details=None):
        super().__init__(message, category="dns_error", details=details)


class APIConnectionError(FlightSearchError):
    """Raised for timeouts and transport-level network errors."""

    def __init__(self, message, category="network_error", details=None):
        super().__init__(message, category=category, details=details)


class APIResponseError(FlightSearchError):
    """Raised when the flight API returns an HTTP error or invalid JSON."""

    def __init__(self, message, status_code=None, category="http_error", details=None):
        super().__init__(message, category=category, details=details)
        self.status_code = status_code


def load_local_env(env_path=None):
    """Load key=value pairs from .env into os.environ without overwriting existing values."""
    path = Path(env_path) if env_path else Path(__file__).resolve().parent / ".env"

    if not path.exists():
        return False

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

    return True


def check_ollama_status(model=None, timeout=2.0):
    """Check whether local Ollama is reachable and which matching model is available."""
    base_url = os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL).rstrip("/")
    target_model = model or os.environ.get("OLLAMA_MODEL", MODEL)
    try:
        req = urllib.request.Request(f"{base_url}/api/tags")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = [m.get("name", "") for m in payload.get("models", []) if isinstance(m, dict)]
        selected_model = None
        if target_model in models:
            selected_model = target_model
        else:
            for candidate in models:
                if candidate.startswith(target_model.split(":")[0]):
                    selected_model = candidate
                    break
            if not selected_model and models:
                selected_model = models[0]
        return {
            "available": bool(selected_model),
            "reachable": True,
            "provider": "ollama" if selected_model else "none",
            "model": selected_model,
            "models": models,
            "reason": "" if selected_model else "Ollama is running but has no installed models.",
        }
    except Exception as exc:
        return {
            "available": False,
            "reachable": False,
            "provider": "none",
            "model": None,
            "models": [],
            "reason": f"Local Ollama server is unavailable ({exc}).",
        }


def detect_llm_engine(timeout=1.5):
    """Detect the best available zero-cost LLM engine (Cloud free-tier API or local Ollama).

    Priority:
    1. Local Ollama (preserves existing local workflow on developer machines)
    2. Optional free-tier cloud LLM if configured in environment / Streamlit Secrets:
       - GEMINI_API_KEY (Google AI Studio free tier, OpenAI-compatible endpoint)
       - GROQ_API_KEY (Groq free tier, OpenAI-compatible endpoint)
       - LLM_API_KEY + LLM_BASE_URL (custom OpenAI-compatible endpoint)
    3. Honest Rule-Based Fallback (works in cloud with zero LLM credentials)
    """
    load_local_env()

    # Prefer local Ollama when running locally and reachable
    ollama = check_ollama_status(timeout=timeout)
    if ollama.get("available") and ollama.get("model"):
        return {
            "available": True,
            "provider": "ollama",
            "provider_label": "Local Ollama",
            "model": ollama["model"],
            "base_url": os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL).rstrip("/"),
            "reason": "",
        }

    # Optional free cloud LLM: Google AI Studio (Gemini native REST API)
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return {
            "available": True,
            "provider": "gemini",
            "provider_label": "Google Gemini (Cloud)",
            "model": os.environ.get("GEMINI_MODEL", GEMINI_DEFAULT_MODEL).strip() or GEMINI_DEFAULT_MODEL,
            "base_url": GEMINI_API_BASE_URL,
            "reason": "",
        }

    # Optional free cloud LLM: Groq free tier
    if os.environ.get("GROQ_API_KEY"):
        return {
            "available": True,
            "provider": "groq",
            "provider_label": "Groq (Cloud)",
            "model": os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            "base_url": GROQ_OPENAI_CHAT_URL,
            "reason": "",
        }

    # Optional generic OpenAI-compatible endpoint
    if os.environ.get("LLM_API_KEY") and os.environ.get("LLM_BASE_URL"):
        return {
            "available": True,
            "provider": "openai_compatible",
            "provider_label": "Cloud LLM",
            "model": os.environ.get("LLM_MODEL", "gpt-4o-mini"),
            "base_url": os.environ["LLM_BASE_URL"].rstrip("/"),
            "reason": "",
        }

    return {
        "available": False,
        "provider": "fallback",
        "provider_label": "Rule-Based Fallback",
        "model": None,
        "base_url": None,
        "reason": "No local Ollama server or optional cloud LLM key configured; using deterministic fallback.",
    }


CITY_ALIASES = {
    "baghdad": "baghdad",
    "بغداد": "baghdad",
    "istanbul": "istanbul",
    "اسطنبول": "istanbul",
    "إسطنبول": "istanbul",
    "zurich": "zurich",
    "زيورخ": "zurich",
    "switzerland": "zurich",
    "سويسرا": "zurich",
    "dubai": "dubai",
    "دبي": "dubai",
    "doha": "doha",
    "الدوحة": "doha",
    "erbil": "erbil",
    "اربيل": "erbil",
    "أربيل": "erbil",
    "basra": "basra",
    "البصرة": "basra",
    "najaf": "najaf",
    "النجف": "najaf",
    "london": "london",
    "لندن": "london",
    "paris": "paris",
    "باريس": "paris",
    "cairo": "cairo",
    "القاهرة": "cairo",
    "amman": "amman",
    "عمان": "amman",
    "riyadh": "riyadh",
    "الرياض": "riyadh",
    "jeddah": "jeddah",
    "جدة": "jeddah",
    "kuwait": "kuwait city",
    "الكويت": "kuwait city",
    "abu dhabi": "abu dhabi",
    "أبوظبي": "abu dhabi",
    "ankara": "ankara",
    "أنقرة": "ankara",
    "new york": "new york",
    "نيويورك": "new york",
}


def _strip_accents(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", str(text or ""))
        if not unicodedata.combining(ch)
    )


def normalize_city(city):
    city = str(city or "").strip().lower()
    city = re.sub(r"\s+", " ", city)
    if city in CITY_ALIASES:
        return CITY_ALIASES[city]
    ascii_city = _strip_accents(city)
    return CITY_ALIASES.get(ascii_city, ascii_city)


def load_airports():
    if not AIRPORTS_FILE.exists():
        raise FileNotFoundError(
            f"Airport database not found: {AIRPORTS_FILE}"
        )

    airports = {}

    with open(AIRPORTS_FILE, encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            code = (row.get("iata_code") or "").strip().upper()
            raw_city = (row.get("municipality") or "").strip()
            city = _strip_accents(raw_city).lower()
            scheduled = (row.get("scheduled_service") or "").lower()

            if code and city and scheduled == "yes":
                airports.setdefault(city, []).append({
                    "code": code,
                    "name": (row.get("name") or "").strip(),
                    "country": (row.get("iso_country") or "").strip(),
                    "city": raw_city,
                    "type": (row.get("type") or "").strip().lower(),
                })

    return airports


_AIRPORT_TYPE_PRIORITY = {
    "large_airport": 0,
    "medium_airport": 1,
    "small_airport": 2,
}

# Primary international hub codes prioritized when a city has multiple large airports
_PRIMARY_HUB_CODES = {
    "BGW", "EBL", "BSR", "NJF", "ZRH", "GVA", "LHR", "CDG", "IST",
    "DXB", "AUH", "DOH", "AMM", "CAI", "RUH", "JED", "KWI", "JFK",
    "FRA", "MUC", "AMS", "VIE", "MAD", "FCO", "LAX", "ORD", "SIN",
}


def find_airports(city, airports):
    raw_query = str(city or "").strip()
    if not raw_query:
        return []

    upper_query = raw_query.upper()
    if len(upper_query) == 3 and upper_query.isalpha():
        iata_matches = [
            airport
            for city_airports in airports.values()
            for airport in city_airports
            if airport["code"] == upper_query
        ]
        if iata_matches:
            return iata_matches

    normalized = normalize_city(raw_query)

    matches = list(airports.get(normalized, []))

    if not matches:
        matches = [
            airport
            for city_name, city_airports in airports.items()
            if normalized in city_name or city_name in normalized
            for airport in city_airports
        ]

    unique = {}

    for airport in matches:
        unique[airport["code"]] = airport

    return sorted(
        unique.values(),
        key=lambda item: (
            _AIRPORT_TYPE_PRIORITY.get(item.get("type", ""), 3),
            0 if item["code"] in _PRIMARY_HUB_CODES else 1,
            item["name"],
        ),
    )


def choose_airport(city, airports):
    matches = find_airports(city, airports)

    if not matches:
        print(f"No matching airport found for: {city}")
        print("Try entering the city name in English.")
        return None

    if len(matches) == 1:
        airport = matches[0]
        print(
            f"Airport selected for {city}: "
            f"{airport['name']} ({airport['code']})"
        )
        return airport["code"]

    print(f"\nMultiple airports found for {city}:")

    for number, airport in enumerate(matches, 1):
        print(
            f"{number}. {airport['name']} "
            f"({airport['code']}) - {airport['country']}"
        )

    while True:
        choice = input(
            "Choose an airport number, or 0 to cancel: "
        ).strip()

        if choice == "0":
            return None

        if choice.isdigit() and 1 <= int(choice) <= len(matches):
            return matches[int(choice) - 1]["code"]

        print("Invalid selection. Try again.")


def ask_gemma(prompt, model=MODEL, timeout=120, format_json=False):
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
    }
    if format_json:
        payload["format"] = "json"

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result["response"]


def chat_with_ollama(messages, tools=None, model=None, timeout=45, think=False):
    """Call Ollama /api/chat with optional native JSON-schema tool definitions."""
    base_url = os.environ.get("OLLAMA_BASE_URL", OLLAMA_BASE_URL).rstrip("/")
    payload = {
        "model": model or os.environ.get("OLLAMA_MODEL", MODEL),
        "messages": messages,
        "stream": False,
        "think": think,
    }
    if tools:
        payload["tools"] = tools

    request = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    with urllib.request.urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))

    return result.get("message", {})


def _to_gemini_schema(schema):
    """Convert standard OpenAI/JSON-schema parameter definitions to Gemini REST schema format."""
    if not isinstance(schema, dict):
        return schema
    out = {}
    for key, val in schema.items():
        if key == "type" and isinstance(val, str):
            out["type"] = val.upper()
        elif key == "properties" and isinstance(val, dict):
            out["properties"] = {k: _to_gemini_schema(v) for k, v in val.items()}
        elif key == "items" and isinstance(val, dict):
            out["items"] = _to_gemini_schema(val)
        elif key in ("description", "enum", "required"):
            out[key] = val
    return out


def list_gemini_flash_models(api_key, base_url=None, timeout=10):
    """Query Google Gemini /v1beta/models using x-goog-api-key to discover active Flash chat models."""
    endpoint_base = (base_url or GEMINI_API_BASE_URL).rstrip("/")
    cache_key = endpoint_base
    if cache_key in _GEMINI_DISCOVERED_MODELS_CACHE:
        return list(_GEMINI_DISCOVERED_MODELS_CACHE[cache_key])

    req = urllib.request.Request(
        f"{endpoint_base}/models",
        headers={
            "x-goog-api-key": api_key,
            "Accept": "application/json",
            "User-Agent": "FlightWise-AI/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    excluded_tokens = (
        "tts", "audio", "image", "live", "embedding", "computer-use",
        "robotics", "veo", "imagen", "1.0", "1.5", "2.0", "vision",
    )
    candidates = []
    for item in payload.get("models") or []:
        if not isinstance(item, dict):
            continue
        methods = item.get("supportedGenerationMethods") or []
        if "generateContent" not in methods:
            continue
        raw_name = str(item.get("name") or "")
        short_name = raw_name.removeprefix("models/").strip()
        lower = short_name.lower()
        if "flash" not in lower:
            continue
        if any(tok in lower for tok in excluded_tokens):
            continue
        candidates.append(short_name)

    def _rank_model(name):
        lower = name.lower()
        if lower == "gemini-flash-latest":
            return (0, lower)
        if "flash-lite-latest" in lower:
            return (1, lower)
        is_preview = 1 if "preview" in lower or "exp" in lower else 0
        # Prefer newer numeric major/minor versions (e.g., 3.x > 2.5)
        ver_match = re.search(r"gemini-(\d+)(?:\.(\d+))?", lower)
        major = int(ver_match.group(1)) if ver_match else 0
        minor = int(ver_match.group(2) or 0) if ver_match else 0
        is_lite = 1 if "lite" in lower else 0
        return (2, is_preview, -major, -minor, is_lite, lower)

    candidates.sort(key=_rank_model)
    _GEMINI_DISCOVERED_MODELS_CACHE[cache_key] = list(candidates)
    return candidates


def chat_with_gemini(messages, tools=None, model=None, base_url=None, timeout=45):
    """Call Google Gemini native REST API (:generateContent) with full function calling & thoughtSignature support."""
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        raise LLMAPIError("gemini", model or GEMINI_DEFAULT_MODEL, safe_message="GEMINI_API_KEY is not configured.")

    endpoint_base = (base_url or GEMINI_API_BASE_URL).rstrip("/")
    if endpoint_base.endswith("/openai/chat/completions"):
        endpoint_base = GEMINI_API_BASE_URL
    preferred_model = (model or os.environ.get("GEMINI_MODEL", GEMINI_DEFAULT_MODEL) or GEMINI_DEFAULT_MODEL).strip()
    preferred_model = preferred_model.removeprefix("models/")

    # Separate system prompt and build native Gemini contents array
    system_parts = []
    contents = []

    def _append_content(role, parts):
        if not parts:
            return
        if contents and contents[-1]["role"] == role:
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": list(parts)})

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            text = str(msg.get("content") or "").strip()
            if text:
                system_parts.append({"text": text})
        elif role == "user":
            text = str(msg.get("content") or "").strip()
            if text:
                _append_content("user", [{"text": text}])
        elif role == "assistant":
            # Preserve exact native Gemini parts (including thoughtSignature) when available
            raw_parts = msg.get("_gemini_parts")
            if isinstance(raw_parts, list) and raw_parts:
                _append_content("model", raw_parts)
                continue
            parts = []
            text = str(msg.get("content") or "").strip()
            if text:
                parts.append({"text": text})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") if isinstance(tc, dict) else {}
                raw_args = (fn or {}).get("arguments") or {}
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        raw_args = {}
                if not isinstance(raw_args, dict):
                    raw_args = {}
                fc_part = {"functionCall": {"name": (fn or {}).get("name", ""), "args": raw_args}}
                sig = (tc.get("extra_content") or {}).get("google", {}).get("thought_signature") if isinstance(tc, dict) else None
                if sig:
                    fc_part["thoughtSignature"] = sig
                parts.append(fc_part)
            _append_content("model", parts)
        elif role == "tool":
            tool_name = str(msg.get("name") or "tool")
            raw_content = msg.get("content", "")
            parsed_resp = None
            if isinstance(raw_content, dict):
                parsed_resp = raw_content
            else:
                try:
                    loaded = json.loads(str(raw_content))
                    parsed_resp = loaded if isinstance(loaded, dict) else {"result": loaded}
                except (json.JSONDecodeError, TypeError):
                    parsed_resp = {"result": str(raw_content)}
            _append_content(
                "user",
                [{
                    "functionResponse": {
                        "name": tool_name,
                        "response": parsed_resp,
                    }
                }],
            )

    payload = {
        "contents": contents,
        "generationConfig": {"temperature": 0.2},
    }
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}

    if tools:
        declarations = []
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(fn, dict):
                continue
            decl = {
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
            }
            if fn.get("parameters"):
                decl["parameters"] = _to_gemini_schema(fn["parameters"])
            declarations.append(decl)
        if declarations:
            payload["tools"] = [{"functionDeclarations": declarations}]

    def _invoke(target_model):
        url = f"{endpoint_base}/models/{target_model}:generateContent"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "FlightWise-AI/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    tried_models = []
    candidate_queue = [preferred_model]
    for fallback_m in ("gemini-flash-latest", "gemini-2.5-flash", "gemini-2.5-flash-lite"):
        if fallback_m not in candidate_queue:
            candidate_queue.append(fallback_m)

    discovered_checked = False
    last_err = None
    result = None
    active_model = preferred_model

    while candidate_queue:
        cand = candidate_queue.pop(0)
        if cand in tried_models:
            continue
        tried_models.append(cand)
        try:
            result = _invoke(cand)
            active_model = cand
            break
        except urllib.error.HTTPError as err:
            err_status, safe_msg = _parse_http_error_body(err, secret_value=api_key)
            last_err = LLMAPIError("gemini", cand, status_code=err.code, error_status=err_status, safe_message=safe_msg)
            # On 401/403 API key errors, stop immediately (retrying other models won't fix a bad key)
            if err.code == 401 or (err.code == 403 and "api key" in safe_msg.lower()):
                raise last_err from err
            # On 404 (deprecated/unknown model) or 429 (per-model quota), try discovered active models
            if err.code in (404, 429) and not discovered_checked:
                discovered_checked = True
                for disc in list_gemini_flash_models(api_key, base_url=endpoint_base, timeout=min(10, timeout)):
                    if disc not in tried_models and disc not in candidate_queue:
                        candidate_queue.append(disc)
                continue
            if err.code in (404, 429) and candidate_queue:
                continue
            raise last_err from err
        except (urllib.error.URLError, TimeoutError, socket.timeout) as err:
            safe_msg = _redact_secret_text(str(err), secret_value=api_key)[:220]
            raise LLMAPIError("gemini", cand, status_code=None, error_status="NETWORK_ERROR", safe_message=safe_msg) from err

    if result is None:
        raise last_err or LLMAPIError("gemini", preferred_model, safe_message="No Gemini model responded.")

    candidates = result.get("candidates") or []
    if not candidates:
        block_reason = str((result.get("promptFeedback") or {}).get("blockReason") or "")
        if block_reason:
            raise LLMAPIError("gemini", active_model, error_status=block_reason, safe_message="Response blocked by safety filter.")
        return {"role": "assistant", "content": "", "_model_used": active_model}

    content_obj = candidates[0].get("content") or {}
    raw_parts = content_obj.get("parts") or []

    text_chunks = []
    tool_calls = []
    for idx, part in enumerate(raw_parts):
        if not isinstance(part, dict):
            continue
        # Skip internal thought text parts when assembling user-visible content
        if part.get("thought") is True:
            continue
        if part.get("text"):
            text_chunks.append(str(part["text"]))
        if isinstance(part.get("functionCall"), dict):
            fc = part["functionCall"]
            tc_entry = {
                "id": f"gemini_call_{idx}_{fc.get('name', 'tool')}",
                "type": "function",
                "function": {
                    "name": fc.get("name", ""),
                    "arguments": fc.get("args") or {},
                },
            }
            if part.get("thoughtSignature"):
                tc_entry["extra_content"] = {"google": {"thought_signature": part["thoughtSignature"]}}
            tool_calls.append(tc_entry)

    msg_out = {
        "role": "assistant",
        "content": "\n".join(text_chunks).strip(),
        "_gemini_parts": raw_parts,
        "_model_used": active_model,
    }
    if tool_calls:
        msg_out["tool_calls"] = tool_calls
    return msg_out


def chat_with_openai_compatible(messages, tools=None, model=None, provider="groq", base_url=None, timeout=45):
    """Call an OpenAI-compatible chat/completions endpoint (Groq, custom, or Gemini fallback) using stdlib urllib."""
    api_key = None
    endpoint = base_url

    if provider == "gemini":
        return chat_with_gemini(messages=messages, tools=tools, model=model, base_url=base_url, timeout=timeout)
    if provider == "groq":
        api_key = (os.environ.get("GROQ_API_KEY") or "").strip()
        endpoint = endpoint or GROQ_OPENAI_CHAT_URL
        model = model or os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
    else:
        api_key = (os.environ.get("LLM_API_KEY") or "").strip()
        endpoint = endpoint or os.environ.get("LLM_BASE_URL", "")
        if endpoint and not endpoint.endswith("/chat/completions"):
            endpoint = endpoint.rstrip("/") + "/chat/completions"

    if not api_key or not endpoint:
        raise LLMAPIError(provider, model or "unknown", safe_message="Cloud LLM credentials or endpoint not configured.")

    norm_messages = []
    for msg in messages:
        role = msg.get("role")
        if role == "tool":
            tool_msg = {
                "role": "tool",
                "tool_call_id": msg.get("tool_call_id") or f"call_{msg.get('name', 'tool')}",
                "content": str(msg.get("content", "")),
            }
            if msg.get("name"):
                tool_msg["name"] = msg["name"]
            norm_messages.append(tool_msg)
        elif role == "assistant" and msg.get("tool_calls"):
            formatted_tcs = []
            for idx, tc in enumerate(msg["tool_calls"]):
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
                tc_obj = {
                    "id": tc.get("id") or f"call_{fn.get('name', 'tool')}_{idx}",
                    "type": "function",
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": args_str,
                    },
                }
                if isinstance(tc, dict) and tc.get("extra_content"):
                    tc_obj["extra_content"] = tc["extra_content"]
                formatted_tcs.append(tc_obj)
            asst_msg = {
                "role": "assistant",
                "tool_calls": formatted_tcs,
            }
            if msg.get("content"):
                asst_msg["content"] = str(msg["content"])
            norm_messages.append(asst_msg)
        else:
            norm_messages.append({
                "role": role,
                "content": str(msg.get("content", "")),
            })

    payload = {
        "model": model,
        "messages": norm_messages,
        "temperature": 0.2,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "FlightWise-AI/1.0",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        err_status, safe_msg = _parse_http_error_body(err, secret_value=api_key)
        raise LLMAPIError(provider, model, status_code=err.code, error_status=err_status, safe_message=safe_msg) from err
    except (urllib.error.URLError, TimeoutError, socket.timeout) as err:
        safe_msg = _redact_secret_text(str(err), secret_value=api_key)[:220]
        raise LLMAPIError(provider, model, status_code=None, error_status="NETWORK_ERROR", safe_message=safe_msg) from err

    choices = result.get("choices") or []
    if not choices:
        return {"role": "assistant", "content": ""}
    return choices[0].get("message") or {"role": "assistant", "content": ""}


def extract_json(text):
    text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "").strip()

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end < start:
        raise ValueError("Could not extract JSON from Gemma response.")

    return json.loads(text[start:end + 1])


def get_search_criteria():
    user_request = input(
        "Enter route, departure date, and optional budget: "
    )

    prompt = f"""
Extract flight search information from the user's request.
Return only one JSON object with these keys:
origin, destination, departure_date, budget, budget_currency.

Return origin and destination as city names in English.
Translate Arabic city names to English when possible.
Use YYYY-MM-DD for departure_date.
Use a number for budget, or null if missing.
Use USD, EUR, or IQD for budget_currency, or null if missing.
Do not guess a missing departure date.
Do not include Markdown or explanations.

User request: {user_request}
"""

    return extract_json(ask_gemma(prompt))


def search_flights(origin, destination, departure_date, timeout=60):
    load_local_env()
    api_key = os.environ.get("DRCT_API_KEY")

    if not api_key:
        raise MissingAPIKeyError(
            "DRCT_API_KEY is not loaded. Ensure .env contains DRCT_API_KEY or source .env first."
        )

    payload = {
        "flights": [{
            "departure_airport_code": origin,
            "arrival_airport_code": destination,
            "departure_date": departure_date
        }],
        "passengers": [{"type": "ADT"}]
    }

    request = urllib.request.Request(
        DRCT_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "DRCT-Version": "2026-09-01"
        }
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        raw_detail = error.read().decode("utf-8", errors="replace")[:500]
        if error.code in (401, 403):
            raise APIResponseError(
                "Flight API authentication failed. Please verify your DRCT_API_KEY in .env.",
                status_code=error.code,
                category="auth_error",
                details=f"HTTP {error.code}",
            ) from error
        raise APIResponseError(
            f"The flight API returned HTTP {error.code}. Please try again or adjust your route/date.",
            status_code=error.code,
            category="http_error",
            details=raw_detail,
        ) from error
    except urllib.error.URLError as error:
        reason = error.reason
        if isinstance(reason, socket.gaierror) or "nodename nor servname" in str(reason).lower():
            raise NetworkResolutionError(
                "Could not resolve the flight API hostname (sandbox-api.drct.aero). "
                "Check your internet connection, VPN/DNS settings, or ensure the app is not running in a network-restricted environment.",
                details=str(reason),
            ) from error
        if isinstance(reason, (TimeoutError, socket.timeout)) or "timed out" in str(reason).lower():
            raise APIConnectionError(
                "The flight search timed out while waiting for sandbox-api.drct.aero. Please try again.",
                category="timeout",
                details=str(reason),
            ) from error
        raise APIConnectionError(
            "Unable to reach the flight search API (sandbox-api.drct.aero). Check your network connection and try again.",
            category="network_error",
            details=str(reason),
        ) from error
    except (TimeoutError, socket.timeout) as error:
        raise APIConnectionError(
            "The flight search timed out while waiting for sandbox-api.drct.aero. Please try again.",
            category="timeout",
            details=str(error),
        ) from error

    try:
        data = json.loads(body)
    except json.JSONDecodeError as error:
        raise APIResponseError(
            "The flight API returned an unreadable response.",
            category="invalid_response",
            details=str(error),
        ) from error

    if data is None or data == []:
        return {"flights_options": [], "segments": [], "fares": []}

    if not isinstance(data, dict):
        raise APIResponseError(
            "The flight API returned an unexpected payload format.",
            category="invalid_response",
        )

    return data


AIRPORT_TIMEZONES = {
    "BGW": "Asia/Baghdad",
    "EBL": "Asia/Baghdad",
    "BSR": "Asia/Baghdad",
    "NJF": "Asia/Baghdad",
    "IST": "Europe/Istanbul",
    "SAW": "Europe/Istanbul",
    "ESB": "Europe/Istanbul",
    "ZRH": "Europe/Zurich",
    "GVA": "Europe/Zurich",
    "LHR": "Europe/London",
    "LGW": "Europe/London",
    "STN": "Europe/London",
    "CDG": "Europe/Paris",
    "ORY": "Europe/Paris",
    "DXB": "Asia/Dubai",
    "AUH": "Asia/Dubai",
    "DOH": "Asia/Qatar",
    "AMM": "Asia/Amman",
    "CAI": "Africa/Cairo",
    "RUH": "Asia/Riyadh",
    "JED": "Asia/Riyadh",
    "KWI": "Asia/Kuwait",
    "JFK": "America/New_York",
    "EWR": "America/New_York",
    "FRA": "Europe/Berlin",
    "MUC": "Europe/Berlin",
    "AMS": "Europe/Amsterdam",
    "VIE": "Europe/Vienna",
}


def _parse_iso_datetime(value, date_value=None):
    if not value:
        return None
    if isinstance(value, datetime):
        return value
    value = str(value).strip()
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        pass
    parsed_date = None
    if date_value:
        try:
            parsed_date = date.fromisoformat(str(date_value)[:10])
        except ValueError:
            pass
    try:
        parsed_time = time.fromisoformat(value)
        if parsed_date:
            return datetime.combine(parsed_date, parsed_time)
    except ValueError:
        pass
    return None


def _get_segment_datetime(segment, kind):
    value = segment.get(f"{kind}_time")
    date_value = segment.get(f"{kind}_date") or segment.get(f"{kind}_datetime")
    parsed = _parse_iso_datetime(value, date_value)
    if parsed is None and date_value and value:
        parsed = _parse_iso_datetime(f"{date_value}T{value}")
    if parsed is None:
        return None
    airport_key = "departure_airport" if kind == "departure" else "arrival_airport"
    airport = segment.get(airport_key) or {}
    airport_code = str(airport.get("code", "") if isinstance(airport, dict) else "").upper()
    tz_name = AIRPORT_TIMEZONES.get(airport_code)
    if parsed.tzinfo is None and tz_name:
        try:
            parsed = parsed.replace(tzinfo=ZoneInfo(tz_name))
        except Exception:
            pass
    return parsed


def _elapsed_seconds(start, end):
    if start is None or end is None:
        return None
    if (start.tzinfo is None) != (end.tzinfo is None):
        start = start.replace(tzinfo=None)
        end = end.replace(tzinfo=None)
    return int((end - start).total_seconds())


def _format_baggage_items(baggage_raw):
    items = []
    if not baggage_raw:
        return items
    if isinstance(baggage_raw, dict):
        baggage_list = [baggage_raw]
    elif isinstance(baggage_raw, list):
        baggage_list = baggage_raw
    else:
        return [str(baggage_raw)]

    for entry in baggage_list:
        if not isinstance(entry, dict):
            items.append(str(entry))
            continue
        qty = entry.get("quantity", 1)
        b_type = str(entry.get("type", "bag")).replace("_", " ").strip()
        max_weight = entry.get("max_weight") or {}
        if isinstance(max_weight, dict) and max_weight.get("value") is not None:
            unit = str(max_weight.get("unit", "kg")).lower()
            weight_str = f"{max_weight['value']} {unit}"
            items.append(f"{qty}x {b_type} ({weight_str})")
        else:
            items.append(f"{qty}x {b_type}")
    return items


def parse_flight_offers(data):
    """Parse raw DRCT API response into structured, validated flight offer dictionaries."""
    if not isinstance(data, dict):
        return [], 0

    raw_segments = data.get("segments", []) or []
    if isinstance(raw_segments, dict):
        raw_segments = list(raw_segments.values())
    segment_map = {
        str(seg["id"]): seg
        for seg in raw_segments
        if isinstance(seg, dict) and seg.get("id") is not None
    }

    raw_fares = data.get("fares", []) or []
    if isinstance(raw_fares, dict):
        raw_fares = list(raw_fares.values())
    fare_map = {
        str(fare["id"]): fare
        for fare in raw_fares
        if isinstance(fare, dict) and fare.get("id") is not None
    }

    options = data.get("flights_options", []) or []
    if isinstance(options, dict):
        options = [options]

    offers_out = []
    rejected = 0

    for opt_idx, option in enumerate(options):
        if not isinstance(option, dict):
            continue

        flights = option.get("flights", []) or []
        if isinstance(flights, dict):
            flights = [flights]

        flight_segments = []
        flight_journey_seconds = 0
        for flight in flights:
            if not isinstance(flight, dict):
                continue
            try:
                jt = flight.get("journey_time")
                if isinstance(jt, dict):
                    jt = jt.get("seconds") or jt.get("duration")
                if jt is not None and int(jt) > 0:
                    flight_journey_seconds += int(jt)
            except (TypeError, ValueError):
                pass
            for seg_ref in flight.get("segments", []) or []:
                seg = seg_ref if isinstance(seg_ref, dict) else segment_map.get(str(seg_ref))
                if seg:
                    flight_segments.append(seg)

        if not flight_segments:
            continue

        # Validate segment durations and connections.
        segment_times = []
        valid = True
        for seg in flight_segments:
            dep_dt = _get_segment_datetime(seg, "departure")
            arr_dt = _get_segment_datetime(seg, "arrival")
            seg_sec = _elapsed_seconds(dep_dt, arr_dt)
            if seg_sec is not None and seg_sec <= 0:
                valid = False
                break
            segment_times.append((dep_dt, arr_dt))

        layover_details = []
        for idx in range(len(segment_times) - 1):
            curr_arr = segment_times[idx][1]
            next_dep = segment_times[idx + 1][0]
            conn_sec = _elapsed_seconds(curr_arr, next_dep)
            if conn_sec is not None and conn_sec < 0:
                valid = False
                break
            hub_airport = flight_segments[idx].get("arrival_airport") or {}
            layover_details.append({
                "airport_code": hub_airport.get("code", "") if isinstance(hub_airport, dict) else "",
                "airport_name": hub_airport.get("name", "") if isinstance(hub_airport, dict) else "",
                "wait_seconds": conn_sec,
            })

        if not valid:
            rejected += 1
            continue

        # Determine total duration using provider journey_time first.
        total_duration = None
        if flight_journey_seconds > 0:
            total_duration = flight_journey_seconds
            duration_source = "total_journey"
        else:
            opt_jt = option.get("journey_time")
            if isinstance(opt_jt, dict):
                opt_jt = opt_jt.get("seconds") or opt_jt.get("duration")
            try:
                if opt_jt is not None and int(opt_jt) > 0:
                    total_duration = int(opt_jt)
                    duration_source = "total_journey"
            except (TypeError, ValueError):
                total_duration = None

        if total_duration is None:
            dep_first = segment_times[0][0]
            arr_last = segment_times[-1][1]
            span = _elapsed_seconds(dep_first, arr_last)
            if span is not None and span >= 0:
                total_duration = span
                duration_source = "calculated_journey"
            else:
                total_duration = sum(int(s.get("duration") or 0) for s in flight_segments)
                duration_source = "flight_time_only"

        raw_offers = option.get("offers", []) or []
        if isinstance(raw_offers, dict):
            raw_offers = [raw_offers]

        for off_idx, offer in enumerate(raw_offers):
            if not isinstance(offer, dict):
                continue
            price_info = offer.get("price") or offer.get("total_price") or {}
            if isinstance(price_info, dict):
                amount = price_info.get("amount")
                currency = str(price_info.get("currency") or "EUR").upper()
            else:
                amount = price_info
                currency = "EUR"

            try:
                if amount is None:
                    continue
                price_amount = float(amount)
            except (TypeError, ValueError):
                continue

            # Extract base fare and taxes if present.
            base_fare = None
            taxes = None
            price_details = offer.get("price_details") or []
            if isinstance(price_details, list) and price_details:
                first_pd = price_details[0]
                if isinstance(first_pd, dict):
                    fare_obj = first_pd.get("fare") or {}
                    tax_obj = first_pd.get("taxes") or {}
                    try:
                        if isinstance(fare_obj, dict) and fare_obj.get("amount") is not None:
                            base_fare = float(fare_obj["amount"])
                        if isinstance(tax_obj, dict) and tax_obj.get("amount") is not None:
                            taxes = float(tax_obj["amount"])
                    except (TypeError, ValueError):
                        pass

            # Correctly resolve fare references (DRCT returns list of dicts like {"id": ..., "segments": [...]}).
            fare_names = []
            cabin_classes = []
            baggage_items = []
            checked_bag_included = False
            carry_on_included = False

            fare_refs = offer.get("fares", []) or []
            if isinstance(fare_refs, (str, dict)):
                fare_refs = [fare_refs]

            for ref in fare_refs:
                if isinstance(ref, dict):
                    ref_id = ref.get("id")
                    fare_obj = fare_map.get(str(ref_id), ref) if ref_id is not None else ref
                else:
                    fare_obj = fare_map.get(str(ref), {})
                if not isinstance(fare_obj, dict):
                    continue
                fname = fare_obj.get("price_class_name") or fare_obj.get("name")
                if fname and fname not in fare_names:
                    fare_names.append(str(fname))
                cabin = fare_obj.get("cabin_class")
                if cabin and cabin not in cabin_classes:
                    cabin_classes.append(str(cabin))
                raw_baggage = fare_obj.get("baggage") or []
                for b_str in _format_baggage_items(raw_baggage):
                    if b_str not in baggage_items:
                        baggage_items.append(b_str)
                if isinstance(raw_baggage, list):
                    for b_entry in raw_baggage:
                        if isinstance(b_entry, dict):
                            bt = str(b_entry.get("type", "")).lower()
                            if "checked" in bt and int(b_entry.get("quantity") or 0) > 0:
                                checked_bag_included = True
                            if "carry" in bt and int(b_entry.get("quantity") or 0) > 0:
                                carry_on_included = True

            first_seg = flight_segments[0]
            last_seg = flight_segments[-1]
            dep_airport = first_seg.get("departure_airport") or {}
            arr_airport = last_seg.get("arrival_airport") or {}
            carrier = first_seg.get("carrier") or {}

            airlines = []
            flight_numbers = []
            parsed_segments = []
            for seg in flight_segments:
                c = seg.get("carrier") or {}
                a_name = (
                    c.get("airline_name") or c.get("name") or c.get("airline_code")
                    if isinstance(c, dict) else str(c or "Airline")
                ) or "Airline"
                a_code = c.get("airline_code", "") if isinstance(c, dict) else ""
                if a_name not in airlines:
                    airlines.append(a_name)
                fnum = str(seg.get("flight_number") or "").strip()
                full_fnum = f"{a_code}{fnum}" if a_code and fnum and not fnum.startswith(a_code) else fnum
                if full_fnum:
                    flight_numbers.append(full_fnum)
                seg_dep = seg.get("departure_airport") or {}
                seg_arr = seg.get("arrival_airport") or {}
                aircraft = seg.get("aircraft")
                if isinstance(aircraft, dict):
                    aircraft = aircraft.get("name", "")
                parsed_segments.append({
                    "airline": a_name,
                    "airline_code": a_code,
                    "flight_number": full_fnum or fnum or "N/A",
                    "origin_code": seg_dep.get("code", "") if isinstance(seg_dep, dict) else "",
                    "origin_name": seg_dep.get("name", "") if isinstance(seg_dep, dict) else "",
                    "destination_code": seg_arr.get("code", "") if isinstance(seg_arr, dict) else "",
                    "destination_name": seg_arr.get("name", "") if isinstance(seg_arr, dict) else "",
                    "departure_date": str(seg.get("departure_date") or ""),
                    "departure_time": str(seg.get("departure_time") or "--:--"),
                    "arrival_date": str(seg.get("arrival_date") or ""),
                    "arrival_time": str(seg.get("arrival_time") or "--:--"),
                    "duration_seconds": int(seg.get("duration") or 0),
                    "aircraft": str(aircraft or ""),
                    "next_day": bool(seg.get("next_day", False)),
                })

            offers_out.append({
                "id": str(offer.get("id") or f"opt_{opt_idx}_{off_idx}"),
                "airline": airlines[0] if airlines else "Unknown Airline",
                "airlines": airlines,
                "airline_code": carrier.get("airline_code", "") if isinstance(carrier, dict) else "",
                "origin": dep_airport.get("code", "") if isinstance(dep_airport, dict) else "",
                "origin_name": dep_airport.get("name", "") if isinstance(dep_airport, dict) else "",
                "destination": arr_airport.get("code", "") if isinstance(arr_airport, dict) else "",
                "destination_name": arr_airport.get("name", "") if isinstance(arr_airport, dict) else "",
                "departure_date": str(first_seg.get("departure_date") or ""),
                "departure_time": str(first_seg.get("departure_time") or "--:--"),
                "arrival_date": str(last_seg.get("arrival_date") or ""),
                "arrival_time": str(last_seg.get("arrival_time") or "--:--"),
                "duration_seconds": int(total_duration or 0),
                "duration_source": duration_source,
                "stops": max(0, len(flight_segments) - 1),
                "layovers": layover_details,
                "price": price_amount,
                "currency": currency,
                "base_fare": base_fare,
                "taxes": taxes,
                "channel": str(offer.get("channel") or ""),
                "flight_numbers": flight_numbers,
                "fare_name": ", ".join(fare_names) if fare_names else "",
                "cabin_class": ", ".join(cabin_classes) if cabin_classes else "",
                "baggage": baggage_items,
                "checked_bag_included": checked_bag_included,
                "carry_on_included": carry_on_included,
                "segments": parsed_segments,
            })

    return offers_out, rejected



def display_flights(data, budget, budget_currency):
    from datetime import datetime, date, time, timedelta
    from zoneinfo import ZoneInfo

    segments = {
        segment["id"]: segment
        for segment in data.get("segments", [])
    }

    def parse_datetime(value, date_value=None):
        if not value:
            return None

        if isinstance(value, datetime):
            return value

        value = str(value).strip()

        try:
            return datetime.fromisoformat(
                value.replace("Z", "+00:00")
            )
        except ValueError:
            pass

        parsed_date = None

        if date_value:
            try:
                parsed_date = date.fromisoformat(
                    str(date_value)[:10]
                )
            except ValueError:
                pass

        try:
            parsed_time = time.fromisoformat(value)
            if parsed_date:
                return datetime.combine(
                    parsed_date, parsed_time
                )
        except ValueError:
            pass

        return None

    # Airport-local time zones used to calculate real elapsed durations.
    # Add more airport codes here as needed; unknown airports retain local-time
    # arithmetic rather than causing the whole search to fail.
    airport_timezones = {
        "BGW": "Asia/Baghdad",
        "IST": "Europe/Istanbul",
        "SAW": "Europe/Istanbul",
        "ZRH": "Europe/Zurich",
        "LHR": "Europe/London",
        "CDG": "Europe/Paris",
        "DXB": "Asia/Dubai",
        "DOH": "Asia/Qatar",
        "AMM": "Asia/Amman",
        "CAI": "Africa/Cairo",
        "JFK": "America/New_York",
        "EWR": "America/New_York",
    }

    def get_segment_datetime(segment, kind):
        value = segment.get(f"{kind}_time")
        date_value = (
            segment.get(f"{kind}_date")
            or segment.get(f"{kind}_datetime")
        )

        parsed = parse_datetime(value, date_value)
        if parsed is None and date_value and value:
            parsed = parse_datetime(f"{date_value}T{value}")

        if parsed is None:
            return None

        airport_key = "departure_airport" if kind == "departure" else "arrival_airport"
        airport_code = str(
            (segment.get(airport_key) or {}).get("code", "")
        ).upper()
        timezone_name = airport_timezones.get(airport_code)

        # If the API already supplies an offset, preserve it. Otherwise attach
        # the timezone for the airport where this local time is recorded.
        if parsed.tzinfo is None and timezone_name:
            try:
                parsed = parsed.replace(tzinfo=ZoneInfo(timezone_name))
            except Exception:
                pass

        return parsed

    def elapsed_seconds(start, end):
        """Return elapsed seconds without mixing aware and naive datetimes."""
        if start is None or end is None:
            return None
        if (start.tzinfo is None) != (end.tzinfo is None):
            # Avoid TypeError if one airport has no timezone mapping.
            start = start.replace(tzinfo=None)
            end = end.replace(tzinfo=None)
        return int((end - start).total_seconds())

    def display_time_with_date(segment, kind):
        value = segment.get(f"{kind}_time", "Unknown")
        date_value = segment.get(f"{kind}_date")
        if date_value:
            return f"{value} ({date_value})"
        return str(value)

    results = []
    rejected = 0

    for option in data.get("flights_options", []):
        for offer in option.get("offers", []):
            flight_segments = []

            for flight in option.get("flights", []):
                for segment_id in flight.get("segments", []):
                    segment = segments.get(segment_id)
                    if segment:
                        flight_segments.append(segment)

            if not flight_segments:
                continue

            price_info = offer.get("price", {})
            if price_info.get("amount") is None:
                continue

            # Preserve the itinerary order returned by the API.
            first = flight_segments[0]
            last = flight_segments[-1]

            departure_dt = get_segment_datetime(
                first, "departure"
            )
            arrival_dt = get_segment_datetime(
                last, "arrival"
            )

            segment_times = []
            valid = True

            for segment in flight_segments:
                depart = get_segment_datetime(
                    segment, "departure"
                )
                arrive = get_segment_datetime(
                    segment, "arrival"
                )

                segment_seconds = elapsed_seconds(depart, arrive)
                if segment_seconds is not None and segment_seconds <= 0:
                    valid = False
                    break

                segment_times.append((depart, arrive))

            # Reject connections that are impossible according
            # to the dates and times supplied by the API.
            for index in range(len(segment_times) - 1):
                current_arrival = segment_times[index][1]
                next_departure = segment_times[index + 1][0]

                connection_seconds = elapsed_seconds(
                    current_arrival, next_departure
                )
                if connection_seconds is not None and connection_seconds < 0:
                    valid = False
                    break

            if not valid:
                rejected += 1
                continue

            total_duration = None
            layovers = []

            # Prefer the provider's journey_time when present, since it is
            # already an elapsed duration. Otherwise calculate using airport
            # time zones so Baghdad/Istanbul/Zurich offsets are handled.
            journey_time = option.get("journey_time")
            if isinstance(journey_time, dict):
                journey_time = journey_time.get("seconds") or journey_time.get("duration")
            try:
                if journey_time is not None and int(journey_time) > 0:
                    total_duration = int(journey_time)
            except (TypeError, ValueError):
                total_duration = None

            if total_duration is None and departure_dt and arrival_dt:
                seconds = elapsed_seconds(departure_dt, arrival_dt)
                if seconds is not None and seconds >= 0:
                    total_duration = seconds

            for index in range(len(segment_times) - 1):
                current_arrival = segment_times[index][1]
                next_departure = segment_times[index + 1][0]

                if current_arrival and next_departure:
                    layovers.append(
                        elapsed_seconds(current_arrival, next_departure)
                    )
                else:
                    layovers.append(None)

            if total_duration is None:
                # Without full dates, only flight time is reliable.
                total_duration = sum(
                    int(segment.get("duration", 0))
                    for segment in flight_segments
                )
                duration_type = "Flight time only"
            else:
                duration_type = "Total journey time"

            results.append({
                "price": float(price_info["amount"]),
                "currency": price_info.get("currency", ""),
                "airline": first.get(
                    "carrier", {}
                ).get("airline_name", "Unknown"),
                "origin": first.get(
                    "departure_airport", {}
                ).get("code", ""),
                "destination": last.get(
                    "arrival_airport", {}
                ).get("code", ""),
                "departure": first.get("departure_time", ""),
                "arrival": last.get("arrival_time", ""),
                "segments": flight_segments,
                "duration": total_duration,
                "duration_type": duration_type,
                "stops": len(flight_segments) - 1,
                "layovers": layovers,
            })

    budget_currency = str(
        budget_currency or ""
    ).upper()

    currencies = {
        flight["currency"].upper()
        for flight in results
    }

    if budget is not None and results:
        if len(currencies) != 1 or budget_currency not in currencies:
            print(
                "Budget filter skipped: currency mismatch."
            )
        else:
            results = [
                flight for flight in results
                if flight["price"] <= float(budget)
            ]

    if not results:
        print("No valid flight offers found.")
        if rejected:
            print(
                f"Rejected {rejected} offers with invalid connections."
            )
        return

    # Cheapest flights first; shorter journeys break price ties.
    results.sort(
        key=lambda flight: (
            flight["price"],
            flight["duration"]
        )
    )

    print("\nFLIGHT COMPARISON")
    print("=" * 60)

    for number, flight in enumerate(results, 1):
        hours, remainder = divmod(
            flight["duration"], 3600
        )
        minutes = remainder // 60

        print(f"\nOption {number}: {flight['airline']}")
        print(
            f"Route: {flight['origin']} -> "
            f"{flight['destination']}"
        )
        print(f"Departure: {flight['departure']}")
        print(f"Arrival: {flight['arrival']}")
        if flight["segments"]:
            first_date = flight["segments"][0].get("departure_date")
            last_date = flight["segments"][-1].get("arrival_date")
            if first_date:
                print(f"Departure date: {first_date}")
            if last_date:
                print(f"Arrival date: {last_date}")
        print(
            f"{flight['duration_type']}: "
            f"{hours}h {minutes}m"
        )
        print(f"Stops: {flight['stops']}")

        for index, segment in enumerate(
            flight["segments"]
        ):
            carrier = segment.get("carrier", {})
            airline = carrier.get(
                "airline_name", "Unknown"
            )
            flight_number = segment.get(
                "flight_number", "Unknown"
            )
            origin = segment.get(
                "departure_airport", {}
            ).get("code", "")
            destination = segment.get(
                "arrival_airport", {}
            ).get("code", "")

            print(
                f"  {index + 1}. {airline} "
                f"{flight_number}: "
                f"{origin} -> {destination}"
            )
            print(
                f"     Departure: "
                f"{display_time_with_date(segment, 'departure')}"
            )
            print(
                f"     Arrival: "
                f"{display_time_with_date(segment, 'arrival')}"
            )

            if index < len(flight["layovers"]):
                wait = flight["layovers"][index]

                if wait is not None:
                    wait_hours, wait_remainder = divmod(
                        wait, 3600
                    )
                    wait_minutes = wait_remainder // 60
                    print(
                        f"     Connection wait: "
                        f"{wait_hours}h {wait_minutes}m"
                    )

        print(
            f"Price: {flight['price']:.2f} "
            f"{flight['currency']}"
        )
        print("-" * 60)

    if rejected:
        print(
            f"\nNote: {rejected} offers were excluded "
            "because their connection times were invalid."
        )
def main():
    try:
        airports = load_airports()
        criteria = get_search_criteria()

        origin_name = str(criteria.get("origin") or "").strip()
        destination_name = str(
            criteria.get("destination") or ""
        ).strip()

        if not origin_name or not destination_name:
            print("Could not identify both cities. Please try again.")
            return

        origin = choose_airport(origin_name, airports)

        if not origin:
            return

        destination = choose_airport(destination_name, airports)

        if not destination:
            return

        if origin == destination:
            print("Departure and destination airports must be different.")
            return

        departure_date = str(
            criteria.get("departure_date") or ""
        ).strip()

        try:
            parsed_date = date.fromisoformat(departure_date)

            if parsed_date < date.today():
                print("Departure date cannot be in the past.")
                return
        except ValueError:
            print("Please provide a valid date in YYYY-MM-DD format.")
            return

        budget_value = criteria.get("budget")

        try:
            budget = (
                None if budget_value is None
                else float(budget_value)
            )
        except (ValueError, TypeError):
            print("Budget must be a valid number.")
            return

        if budget is not None and budget < 0:
            print("Budget cannot be negative.")
            return

        print("\nSearching flight offers...")

        data = search_flights(
            origin,
            destination,
            departure_date
        )

        with open("drct_debug.json", "w", encoding="utf-8") as file:
             json.dump(data, file, indent=2, ensure_ascii=False)

        print("API response saved to drct_debug.json")
        display_flights(
            data,
            budget,
            criteria.get("budget_currency")
        )

    except urllib.error.HTTPError as error:
        print(f"DRCT API error: HTTP {error.code}")
        print(
            error.read().decode("utf-8", errors="replace")[:1000]
        )
    except Exception as error:
        print(f"Error: {error}")


if __name__ == "__main__":
    main()

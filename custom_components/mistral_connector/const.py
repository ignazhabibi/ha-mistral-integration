"""Constants for the Connector for Mistral AI integration."""

DOMAIN = "mistral_connector"

CONF_API_REGION = "api_region"

# Subentry data keys
CONF_MODEL = "model"
CONF_PROMPT = "prompt"
CONF_TEMPERATURE = "temperature"
CONF_MAX_TOKENS = "max_tokens"
CONF_REASONING_EFFORT = "reasoning_effort"
CONF_STREAMING = "streaming"
CONF_WEB_SEARCH = "web_search"
CONF_VOICE = "voice"
CONF_INSTRUCTION = "instruction"

# Subentry types
SUBENTRY_TYPE_CONVERSATION = "conversation"
SUBENTRY_TYPE_AI_TASK = "ai_task"
SUBENTRY_TYPE_TTS = "tts"
SUBENTRY_TYPE_STT = "stt"

# Platforms each subentry type forwards to.
SUBENTRY_PLATFORMS: dict[str, list[str]] = {
    SUBENTRY_TYPE_CONVERSATION: ["conversation"],
    SUBENTRY_TYPE_AI_TASK: ["ai_task"],
    SUBENTRY_TYPE_TTS: ["tts"],
    SUBENTRY_TYPE_STT: ["stt"],
}

# All platforms this integration can forward to. Unloading always uses this
# full set: when the last subentry of a type is deleted, the current
# subentries no longer imply the platform, but it must still be unloaded.
ALL_PLATFORMS: list[str] = sorted(
    {platform for platforms in SUBENTRY_PLATFORMS.values() for platform in platforms}
)

# Fallback language list for TTS/STT models that do not declare languages.
# Codes are ISO 639-1, which match Home Assistant language codes for the
# most common languages. English comes first because it is the default
# language of entities using this fallback.
DEFAULT_AUDIO_LANGUAGES = [
    "en",
    "de",
    "ar",
    "es",
    "fr",
    "hi",
    "it",
    "ja",
    "ko",
    "nl",
    "pl",
    "pt",
    "ru",
    "tr",
    "zh",
]

# Maximum number of tool-call round trips per conversation turn.
MAX_TOOL_CALL_ROUNDS = 10

# Leaves room for the reasoning that precedes the answer of many models.
DEFAULT_MAX_TOKENS = 3000
DEFAULT_PROMPT = (
    "You are a helpful voice assistant for a smart home. "
    "Answer in the same language the user speaks. Be concise."
)

# Where users create their API key; linked from the config flow.
CONSOLE_URL = "https://console.mistral.ai"

DEFAULT_BASE_URL = "https://api.mistral.ai"
DEFAULT_TIMEOUT = 60
# A complete answer arrives only after all reasoning, which can take minutes.
CHAT_TIMEOUT = 300
CONNECT_TIMEOUT = 10

# Regional inference endpoints. Regional hosting costs 1.1x list price,
# serves only models hosted in that region, and offers no Agents, Batch
# or Files API.
REGION_GLOBAL = "global"
REGION_EU = "eu"
REGION_US = "us"
API_REGIONS = [REGION_GLOBAL, REGION_EU, REGION_US]
DEFAULT_API_REGION = REGION_GLOBAL
REGION_BASE_URLS = {
    REGION_GLOBAL: DEFAULT_BASE_URL,
    REGION_EU: "https://api.eu.mistral.ai",
    REGION_US: "https://api.us.mistral.ai",
}


def api_base_url(region: str | None) -> str:
    """Return the base URL for a region; unknown regions fall back to global."""
    return REGION_BASE_URLS.get(region or DEFAULT_API_REGION, DEFAULT_BASE_URL)


MODELS_PATH = "/v1/models"
CHAT_PATH = "/v1/chat/completions"
CONVERSATIONS_PATH = "/v1/conversations"
TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"
SPEECH_PATH = "/v1/audio/speech"
VOICES_PATH = "/v2/audio/voices"

# Cache time-to-live for the GET /v1/models response, in seconds.
MODELS_CACHE_TTL = 24 * 60 * 60

# Streaming requests use no total timeout (LLM streams can run for minutes);
# limits apply per connection and per socket read instead.
STREAM_CONNECT_TIMEOUT = 10
STREAM_SOCK_READ_TIMEOUT = 120

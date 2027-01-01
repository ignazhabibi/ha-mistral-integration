"""Constants for the Mistral AI integration."""

DOMAIN = "mistral_ai"

DEFAULT_BASE_URL = "https://api.mistral.ai"
DEFAULT_TIMEOUT = 60

MODELS_PATH = "/v1/models"
CHAT_PATH = "/v1/chat/completions"
TRANSCRIPTIONS_PATH = "/v1/audio/transcriptions"
SPEECH_PATH = "/v1/audio/speech"
VOICES_PATH = "/v1/audio/voices"

# Cache time-to-live for the GET /v1/models response, in seconds.
MODELS_CACHE_TTL = 24 * 60 * 60

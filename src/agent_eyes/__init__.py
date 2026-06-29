"""Agent Eyes — local AI vision gateway.

V1.0 exposes an OpenAI-compatible model gateway on the user's own machine.
Pure-text requests are transparently forwarded to a configured main model;
image requests first go through a vision model that produces a Visual Context
Packet, which is then injected into the main model instead of the raw image.
"""

__version__ = "1.0.0"

# Fixed local gateway identity (spec section 4 / 21)
LOCAL_BASE_HOST = "127.0.0.1"
LOCAL_BASE_PORT = 8866
LOCAL_BASE_PATH = "/v1"
LOCAL_DEFAULT_API_KEY = "agent-eyes-local"

# Two explicit route model names (dual-route spec):
#   agent-eyes-main-vision  -> vision packet -> main model (legacy, kept)
#   agent-eyes-vision-direct -> vision model answers directly, no main model
LOCAL_DEFAULT_MODEL = "agent-eyes-main-vision"
LOCAL_VISION_DIRECT_MODEL = "agent-eyes-vision-direct"

# Both model names advertised by /v1/models.
LOCAL_MODELS = (LOCAL_DEFAULT_MODEL, LOCAL_VISION_DIRECT_MODEL)

# User-facing Base URL shown to clients.
LOCAL_BASE_URL = f"http://{LOCAL_BASE_HOST}:{LOCAL_BASE_PORT}{LOCAL_BASE_PATH}"

"""Default options for request pacing, tool compatibility, and memory trimming."""

# Client-side tokens-per-minute pacing. Off unless a limit is configured:
#   rate_limits.tpm: {default: 0, openai-api: 900000, "openai-api:gpt-6.1-terra": 1000000}
# Each request waits until the sliding 60 s window has room for it.
RATE_LIMIT_DEFAULTS = {"enabled": True, "max_wait_seconds": 120, "tpm": {}}

# Per-route tool exclusions: keys match a provider id or any substring of base_url,
# values are tool names omitted from that route's wire payload only. For gateways that
# reject a whole request over a tool's schema (e.g. LLM7 400s on image-param tools).
# Example: {"api.llm7.io": ["vision_analyze"]}
PROVIDER_TOOL_EXCLUSIONS: dict[str, list[str]] = {}

# Return freed glibc pages at agent/TUI cleanup boundaries (no-op elsewhere).
MEMORY_TRIM_DEFAULTS = {
    "enabled": True,
    "cooldown_seconds": 60.0,
    "log_every_n": 1,  # INFO-log every Nth periodic trim; force paths always log.
    # Suppress INFO logs when the readable RSS delta is smaller; 0 = log all.
    "info_log_min_delta_mb": 0.0,
    # The timer lanes' one full gc.collect() per quiet period. Off by default: a full
    # collection holds the GIL for the whole walk, and on a large, partly swapped
    # gateway it has frozen every thread for minutes (#150518). Allocator trimming
    # (where supported) still runs; enable this only when heap growth matters more
    # than the pause on your workload.
    "idle_full_collect": False,
}

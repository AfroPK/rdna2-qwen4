@echo off
REM Claude Code on local Qwen4-35B-A3B (128K) via RustingStrata's native Anthropic /v1/messages API (through llama-swap on :8080).
REM Leaves plain `claude` untouched (all environment variables stay scoped to this script).
setlocal
set "ANTHROPIC_BASE_URL=http://127.0.0.1:8080"
set "ANTHROPIC_AUTH_TOKEN=local"
set "ANTHROPIC_API_KEY="
set "ANTHROPIC_MODEL=qwen4-35b-iq3xxs-local"
set "ANTHROPIC_DEFAULT_MODEL=qwen4-35b-iq3xxs-local"
set "ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-iq3xxs-local"
set "ANTHROPIC_DEFAULT_SONNET_MODEL=qwen4-35b-iq3xxs-local"
set "ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-iq3xxs-local"
set "CLAUDE_CODE_MAX_CONTEXT_TOKENS=131072"
set "CLAUDE_CODE_MAX_OUTPUT_TOKENS=32768"
set "CLAUDE_CODE_EFFORT_LEVEL=high"
set "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1"
set "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1"
REM --strict-mcp-config avoids loading heavy cloud MCP tool schemas into local context.
claude --strict-mcp-config %*

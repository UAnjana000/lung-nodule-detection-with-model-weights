#!/usr/bin/env bash
# Run ONCE on your own machine (Linux or macOS), in the repo root. Not on the GPU instance.
# If your existing ~/.ssh/id_ed25519 has a passphrase, load it into ssh-agent first (jl cannot answer the prompt).
# It installs the Jarvis Labs CLI and its Claude Code skill. jl asks for your API token itself;
# never paste the token into a chat or a file in this repo.
set -euo pipefail

command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv tool install jarvislabs
jl setup --agents claude-code          # prompts for the token from jarvislabs.ai/settings/api-keys
test -f "$HOME/.claude/skills/jarvislabs/SKILL.md" && echo "jarvislabs skill installed"

# SSH key: jl exec/run/upload/download need one, without a passphrase prompt.
if [ -z "$(jl ssh-key list --json | tr -d '[] \n')" ]; then
  [ -f "$HOME/.ssh/id_ed25519.pub" ] || ssh-keygen -t ed25519 -N "" -f "$HOME/.ssh/id_ed25519"
  jl ssh-key add "$HOME/.ssh/id_ed25519.pub" --name "lungscope-$(hostname)"
fi

command -v git-lfs >/dev/null 2>&1 || echo "Install git-lfs before step 00 (apt install git-lfs / brew install git-lfs)."
command -v claude >/dev/null 2>&1 || echo "Install Claude Code: https://docs.anthropic.com/en/docs/claude-code"
jl status
echo "BOOTSTRAP OK"

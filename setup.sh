#!/bin/zsh
# Framewright installer for Apple Silicon Macs. Safe to run again at any time.
#   ./setup.sh            everything needed to edit
#   ./setup.sh models     also download the AI models now instead of on first use
#   ./setup.sh claude     make it available in Claude Code everywhere, loaded only when needed (skill)
#   ./setup.sh unregister undo that
set -e
cd "$(dirname "$0")"
ROOT="$PWD"
say() { print -P "%B$1%b"; }

if [[ "$1" == "claude" ]]; then
  command -v claude >/dev/null || { echo "Claude Code is not installed"; exit 1; }
  # only the skill: a server registered for every project would add its tools to sessions that never edit media
  claude mcp remove --scope user framewright >/dev/null 2>&1 || true
  mkdir -p ~/.claude/skills
  [[ -e ~/.claude/skills/framewright && ! -L ~/.claude/skills/framewright ]] && { echo "~/.claude/skills/framewright exists and is not a link; left alone"; exit 1; }
  ln -sfn "$ROOT/skills/framewright" ~/.claude/skills/framewright
  say "Claude Code can now use Framewright in every project, on demand. Start a new session and ask, or type /framewright."
  echo "To have its tools always at hand in one project, run this in that project's folder:"
  echo "  claude mcp add framewright -- $ROOT/.venv/bin/framewright mcp"
  exit 0
fi
if [[ "$1" == "unregister" ]]; then
  claude mcp remove --scope user framewright || true
  [[ -L ~/.claude/skills/framewright ]] && rm ~/.claude/skills/framewright
  exit 0
fi

[[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || { echo "Framewright needs a Mac with Apple Silicon"; exit 1; }
command -v brew >/dev/null || { echo "Install Homebrew first: https://brew.sh"; exit 1; }

say "1/6 ffmpeg"
[[ -x /opt/homebrew/opt/ffmpeg-full/bin/ffmpeg ]] || brew install ffmpeg-full
command -v uv >/dev/null || brew install uv

say "2/6 Python packages"
uv sync --all-extras

say "3/6 fonts"
./assets/get_fonts.sh

say "4/6 native helpers (Vision, VideoToolbox, sound isolation)"
if xcrun --find swift >/dev/null 2>&1; then
  for s in swift/build_*.sh; do [[ -f "$s" ]] && zsh "$s"; done
else
  echo "Swift not found: run 'xcode-select --install' and this script again to enable the Apple AI tools"
fi

say "5/6 browser for HTML clips"
[[ -d "/Applications/Google Chrome.app" ]] || .venv/bin/playwright install chromium-headless-shell

if [[ "$1" == "models" ]]; then
  say "models"
  .venv/bin/framewright models
fi

say "6/6 check"
.venv/bin/framewright stop >/dev/null 2>&1 || true
.venv/bin/framewright doctor
echo
echo "Next: ./setup.sh claude    (makes it available in Claude Code everywhere)"

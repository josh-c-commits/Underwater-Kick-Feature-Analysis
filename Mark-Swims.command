#!/bin/zsh
set -e
cd -- "${0:A:h}"
export PATH="$HOME/.local/bin:$PATH"
export MPLBACKEND=MacOSX
exec uv run python -m analysis mark-swim josh_front_01 josh_back_01

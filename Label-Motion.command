#!/bin/zsh
set -e
cd -- "${0:A:h}"
export PATH="$HOME/.local/bin:$PATH"
exec uv run python -m analysis label-motion josh_front_01 josh_back_01 --fast --foot ankle "$@"

#!/usr/bin/env bash
# Starts vecbench and opens it in the browser. The first start installs what it needs into this
# folder; later starts only do what changed. Options go to `vecbench serve`, for example:
#   ./start.sh --port 8001
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

fail() {
  printf '%s\n' "$@" >&2
  exit 1
}

# Vite needs Node.js 20.19 or later in version 20, 22.12 or later in version 22, or a newer one.
node_can_build() {
  command -v node >/dev/null && command -v npm >/dev/null || return 1
  local version major minor
  version=$(node --version)
  version=${version#v}
  major=${version%%.*}
  minor=${version#*.}
  minor=${minor%%.*}
  ((major == 20 && minor >= 19 || major == 22 && minor >= 12 || major > 22))
}

command -v uv >/dev/null ||
  fail "vecbench needs uv, which installs Python and the packages." \
    "Get it here, then start again: https://docs.astral.sh/uv/getting-started/installation/"

page=frontend/dist/index.html
sources=(frontend/src frontend/index.html frontend/package.json frontend/package-lock.json
  frontend/vite.config.ts)
build=no
if [[ ! -f $page || -n $(find "${sources[@]}" -newer "$page" -print) ]]; then
  build=yes
  node_can_build ||
    fail "vecbench needs Node.js 20.19 or later (22.12 or later in version 22) to build its page." \
      "Get it here, then start again: https://nodejs.org/en/download"
fi

echo "Checking the Python packages ..."
# Without the developer tools; --inexact leaves them in place for a developer who has them.
uv sync --locked --no-dev --inexact --extra qdrant --extra s3vectors --extra rag

if [[ $build == yes ]]; then
  echo "Building the page ..."
  (cd frontend && npm ci --no-audit --no-fund && npm run build)
fi

echo "Starting vecbench. Press Ctrl+C here to stop it."
exec uv run --no-sync vecbench serve --open "$@"

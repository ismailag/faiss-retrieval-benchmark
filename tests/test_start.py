"""start.sh, run for real with stand-ins for uv, node and npm that only write down their call."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parent.parent / "start.sh"
SYNC = "uv sync --locked --no-dev --inexact --extra qdrant --extra s3vectors --extra rag"
BUILD = ["npm ci --no-audit --no-fund", "npm run build"]
SERVE = "uv run --no-sync vecbench serve --open"


class Checkout:
    """A copy of the repository's start script, web sources and tools in a temporary folder."""

    def __init__(self, root: Path) -> None:
        self.root = root / "a checkout"
        self.tools = root / "tools"
        self.calls = root / "calls.txt"
        (self.root / "frontend" / "src").mkdir(parents=True)
        for name in ("index.html", "package.json", "package-lock.json", "vite.config.ts"):
            (self.root / "frontend" / name).touch()
        self.source = self.root / "frontend" / "src" / "App.tsx"
        self.source.touch()
        shutil.copy(SCRIPT, self.root)
        self.tools.mkdir()
        # Only these: a real uv or node on this machine must not be found.
        for name in ("bash", "dirname", "find", "mkdir"):
            found = shutil.which(name)
            assert found is not None
            (self.tools / name).symlink_to(found)
        self.add_tool("uv")
        self.add_node("v20.19.0")
        # The build runs in frontend/ and leaves the page there.
        self.add_tool("npm", 'if [ "$1" = run ]; then mkdir -p dist; : > dist/index.html; fi')

    def add_tool(self, name: str, then: str = "") -> None:
        path = self.tools / name
        path.write_text(f'#!/bin/sh\necho "{name} $*" >> "{self.calls}"\n{then}\n')
        path.chmod(0o755)

    def add_node(self, version: str) -> None:
        path = self.tools / "node"
        path.write_text(f"#!/bin/sh\necho {version}\n")
        path.chmod(0o755)

    def start(self, *args: str) -> subprocess.CompletedProcess[str]:
        """Run the script from another folder, as a double click or a full path would."""
        self.calls.unlink(missing_ok=True)
        return subprocess.run(
            [str(self.root / "start.sh"), *args],
            cwd=self.tools,
            env={"PATH": str(self.tools)},
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )

    def called(self) -> list[str]:
        return self.calls.read_text().splitlines() if self.calls.exists() else []


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


def test_the_first_start_installs_builds_and_opens_the_app(checkout: Checkout) -> None:
    run = checkout.start()

    assert run.returncode == 0, run.stderr
    assert checkout.called() == [SYNC, *BUILD, SERVE]


def test_the_next_start_does_not_build_again(checkout: Checkout) -> None:
    checkout.start()
    (checkout.tools / "node").unlink()

    run = checkout.start()

    assert run.returncode == 0, run.stderr
    assert checkout.called() == [SYNC, SERVE]


@pytest.mark.parametrize("name", ["src/App.tsx", "package-lock.json"])
def test_a_changed_web_app_is_built_again(checkout: Checkout, name: str) -> None:
    checkout.start()
    page = checkout.root / "frontend" / "dist" / "index.html"
    later = page.stat().st_mtime + 10
    os.utime(checkout.root / "frontend" / name, (later, later))

    checkout.start()

    assert checkout.called() == [SYNC, *BUILD, SERVE]


def test_options_go_to_the_server(checkout: Checkout) -> None:
    checkout.start("--port", "8001", "--data-dir", "my data")

    assert checkout.called()[-1] == f"{SERVE} --port 8001 --data-dir my data"


def test_without_uv_the_script_says_where_to_get_it(checkout: Checkout) -> None:
    (checkout.tools / "uv").unlink()

    run = checkout.start()

    assert run.returncode == 1
    assert "https://docs.astral.sh/uv/" in run.stderr
    assert checkout.called() == []


@pytest.mark.parametrize("version", [None, "v18.20.4", "v20.18.3", "v21.7.0", "v22.11.0"])
def test_a_missing_or_old_node_stops_before_anything_is_installed(
    checkout: Checkout, version: str | None
) -> None:
    if version is None:
        (checkout.tools / "node").unlink()
    else:
        checkout.add_node(version)

    run = checkout.start()

    assert run.returncode == 1
    assert "Node.js 20.19" in run.stderr
    assert "https://nodejs.org" in run.stderr
    assert checkout.called() == []


@pytest.mark.parametrize("version", ["v20.19.5", "v22.12.0", "v24.0.1"])
def test_a_node_that_can_build_the_app_is_accepted(checkout: Checkout, version: str) -> None:
    checkout.add_node(version)

    assert checkout.start().returncode == 0
    assert checkout.called()[1:3] == BUILD


def test_a_failed_build_does_not_start_the_server(checkout: Checkout) -> None:
    checkout.add_tool("npm", "exit 7")

    run = checkout.start()

    assert run.returncode == 7
    assert checkout.called() == [SYNC, BUILD[0]]

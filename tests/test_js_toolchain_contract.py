"""Keep JavaScript linting on a pinned Bun and stop retired tools from returning."""
import json
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RETIRED_PACKAGE = re.compile(
    r"^(eslint|prettier|oxlint|oxfmt|standard|xo|jshint|stylelint|@biomejs/biome|dprint|lint-staged)$"
    r"|^(@eslint/|@typescript-eslint/|typescript-eslint$|eslint-(plugin|config)-|prettier-plugin-|oxlint-)"
)
RETIRED_CONFIG = re.compile(
    r"(^|/)(\.eslintrc(\..+)?|\.eslintignore|eslint\.config\.\w+|\.prettierrc(\..+)?|\.prettierignore"
    r"|prettier\.config\.\w+|\.?oxlintrc\.jsonc?|oxlint\.config\.\w+|\.oxfmtrc\.jsonc?|biome\.jsonc?"
    r"|\.jshintrc|\.stylelintrc(\..+)?|dprint\.json|\.lintstagedrc(\..+)?)$"
)
RETIRED_COMMAND = re.compile(
    r"\bnode\s+(--check|-c)\b|\bnpm\s+(ci|install|i)\b|\bcache:\s*['\"]?npm\b|\b(npx|bunx|npm exec|bun x)\s+(--?\S+\s+)*(eslint|prettier|oxlint|oxfmt|biome|@biomejs/biome)\b"
    r"|(^|[;&|]\s*|run:\s*|\"\s*)(eslint|prettier|oxlint|oxfmt|biome)\s"
)
BUN_LINT = re.compile(r"\bbun\s+(?:run\s+)?(lint|fmt)\b[^\n;&|]*")
SETUP_BUN = re.compile(r"uses:\s*oven-sh/setup-bun@(\S+)[^\n]*\n(?P<body>(?:[ \t]+(?!- )[^\n]*\n)*)")


def tool_problems(text: str) -> list[str]:
    """Return toolchain violations in a workflow, script or package.json."""
    text = re.sub(r"\\\n\s*", " ", text)
    lines = [line for line in text.splitlines(keepends=True) if not line.lstrip().startswith("#")]
    text = "".join(lines)
    problems = [f"retired command: {line.strip()}" for line in lines if RETIRED_COMMAND.search(line)]
    for match in BUN_LINT.finditer(text):
        command = match.group(0)
        if "--no-script" not in command:
            problems.append(f"missing --no-script: {command}")
        if match.group(1) == "lint" and not re.search(r"--threads=[1-9]\d*\b", command):
            problems.append(f"uncapped bun lint: {command}")
    for match in SETUP_BUN.finditer(text):
        if not re.fullmatch(r"[0-9a-f]{40}", match.group(1)):
            problems.append(f"setup-bun is not pinned to a commit: {match.group(1)}")
        if not re.search(r"bun-version-file:\s*\.bun-version\b", match.group("body")):
            problems.append("setup-bun does not read .bun-version")
    return problems


def _tracked() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return [path for path in result.stdout.splitlines() if (ROOT / path).is_file()]


def test_bun_is_pinned_to_an_exact_supported_version():
    version = (ROOT / ".bun-version").read_text().strip()
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert tuple(map(int, version.split("."))) >= (1, 5, 0)


def test_root_lint_config_stops_parent_directory_lookup():
    assert "lint" in tomllib.loads((ROOT / "bunfig.toml").read_text())


def test_retired_packages_and_configs_stay_out():
    tracked = _tracked()
    assert [path for path in tracked if RETIRED_CONFIG.search(path)] == []
    for path in (path for path in tracked if Path(path).name == "package.json"):
        manifest = json.loads((ROOT / path).read_text())
        names = [name for key in manifest if key.lower().endswith("dependencies") for name in manifest[key]]
        assert [name for name in names if RETIRED_PACKAGE.search(name)] == [], path
        assert not {"eslintConfig", "prettier", "lint-staged"} & manifest.keys(), path
        # Bun before 1.5 has no built-in linter, so `bun lint` would run such a script in an endless loop.
        assert not {"lint", "fmt"} & manifest.get("scripts", {}).keys(), path


def test_bun_lock_is_the_only_root_lockfile():
    lockfiles = {"bun.lock", "bun.lockb", "package-lock.json", "npm-shrinkwrap.json", "yarn.lock", "pnpm-lock.yaml"}
    assert {name for name in lockfiles if (ROOT / name).exists()} == {"bun.lock"}


def test_commands_use_the_pinned_capped_toolchain():
    checked = [
        path for path in _tracked()
        if path.startswith((".github/workflows/", ".github/scripts/"))
        or (path.startswith("scripts/") and path.endswith(".sh"))
        or Path(path).name == "package.json"
    ]
    problems = {path: found for path in checked if (found := tool_problems((ROOT / path).read_text()))}
    assert problems == {}


def test_ci_lints_the_whole_repository():
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    assert re.search(r"(?m)^        run: bun lint --no-script --threads=4 --quiet$", workflow)


@pytest.mark.parametrize("snippet", [
    "run: node --check static/app.js",
    "run: npm ci --ignore-scripts",
    "  cache: npm",
    "run: npx eslint .",
    "run: npx --yes prettier --check .",
    '"lint": "eslint ."',
    "run: bun lint --no-script",
    "run: bun lint --threads=4",
    "run: bun lint --no-script \\\n  --quiet",
    "run: bun fmt --check",
    "- uses: oven-sh/setup-bun@v2\n  with:\n    bun-version-file: .bun-version\n",
    f"- uses: oven-sh/setup-bun@{'a' * 40}\n  with:\n    bun-version: latest\n",
    f"- uses: oven-sh/setup-bun@{'a' * 40}\n- uses: x/y@z\n  with:\n    bun-version-file: .bun-version\n",
])
def test_guard_rejects_drift(snippet):
    assert tool_problems(snippet)


@pytest.mark.parametrize("snippet", [
    "run: bun lint --no-script --threads=4 --quiet",
    "run: bun lint --no-script \\\n  --threads=2 static/app.js",
    "run: node --test tests/a.test.mjs",
    f"- uses: oven-sh/setup-bun@{'a' * 40}  # v2\n  with:\n    bun-version-file: .bun-version\n",
])
def test_guard_accepts_the_supported_commands(snippet):
    assert tool_problems(snippet) == []

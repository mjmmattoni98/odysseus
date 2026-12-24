"""The upstream sync merges by formatted content, so layout alone never conflicts."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ("merge_formatted.sh", "sync_upstream.sh")


def _bun_is_supported() -> bool:
    if shutil.which("bun") is None:
        return False
    version = subprocess.run(["bun", "--version"], capture_output=True, text=True).stdout
    return tuple(int(part) for part in version.strip().split(".")[:2]) >= (1, 5)


pytestmark = pytest.mark.skipif(not _bun_is_supported(), reason="Bun 1.5 or newer is required")

BASE = {
    "app.js": "function a(){return 1}\n\n\n\nfunction b(){return 2}\n",
    "gone.js": "export const x=1\n",
    "static/sw.js": "const CACHE_NAME = 'odysseus-v1-base';\n",
}


@pytest.fixture
def sync(tmp_path):
    """Return a function that merges upstream edits into a formatted fork."""
    env = {
        **{key: value for key, value in os.environ.items() if not key.startswith("GIT_")},
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
    }

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, env=env, check=True, capture_output=True)

    def commit(files):
        for name, content in files.items():
            path = tmp_path / name
            if content is None:
                path.unlink()
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
        git("add", "--all")
        git("commit", "--quiet", "--message", "change")

    def run(fork, upstream):
        git("init", "--quiet", "--initial-branch=dev")
        commit(BASE)
        git("branch", "upstream")
        for script in SCRIPTS:
            target = tmp_path / ".github/scripts" / script
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(ROOT / ".github/scripts" / script, target)
        (tmp_path / "bunfig.toml").write_text("[fmt]\nsingleQuote = true\n")
        subprocess.run(["bun", "fmt", "--no-script"], cwd=tmp_path, env=env, check=True, capture_output=True)
        commit(fork)
        git("checkout", "--quiet", "upstream")
        commit(upstream)
        git("checkout", "--quiet", "dev")
        return subprocess.run(
            ["bash", ".github/scripts/sync_upstream.sh", "upstream"],
            cwd=tmp_path, env=env, capture_output=True, text=True,
        )

    return run


def test_layout_differences_merge_and_come_out_formatted(sync, tmp_path):
    result = sync(
        {"app.js": "function a() {\n  return 10;\n}\n\nfunction b() {\n  return 2;\n}\n"},
        {"app.js": "function a(){return 1}\n\n\n\nfunction b(){return 20}\n", "new.js": "const y=1\n", "gone.js": None},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "app.js").read_text() == (
        "function a() {\n  return 10;\n}\n\nfunction b() {\n  return 20;\n}\n"
    )
    assert (tmp_path / "new.js").read_text() == "const y = 1;\n"
    assert not (tmp_path / "gone.js").exists()


def test_cache_name_follows_upstream(sync, tmp_path):
    result = sync(
        {"static/sw.js": "const CACHE_NAME = 'odysseus-v2-mine';\n"},
        {"static/sw.js": "const CACHE_NAME = 'odysseus-v2-theirs';\n"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "static/sw.js").read_text() == "const CACHE_NAME = 'odysseus-v2-theirs-fork';\n"


@pytest.mark.parametrize("upstream", [
    {"app.js": "function a(){return 11}\n\n\n\nfunction b(){return 2}\n"},
    {"app.js": None},
])
def test_real_conflicts_still_stop_the_sync(sync, upstream):
    result = sync({"app.js": "function a() {\n  return 10;\n}\n\nfunction b() {\n  return 2;\n}\n"}, upstream)
    assert result.returncode == 1
    assert "app.js" in result.stdout

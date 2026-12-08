"""Search and content caching with LRU eviction."""

import hashlib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict

from core.constants import WEB_CACHE_DIR

logger = logging.getLogger(__name__)

# Cache directories
CACHE_DIR = Path(WEB_CACHE_DIR)
SEARCH_CACHE_DIR = CACHE_DIR / "search"
CONTENT_CACHE_DIR = CACHE_DIR / "content"
CACHE_MAX_ENTRIES = 1000

# Create cache directories. Guarded so an unwritable path (e.g. a read-only
# mount) degrades to no-disk-cache instead of crashing module import.
try:
    SEARCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    CONTENT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
except OSError as _e:
    logger.warning("Search cache directory unavailable (%s); disk cache disabled", _e)

# Track cache size for LRU eviction
search_cache_index: Dict[str, datetime] = {}
content_cache_index: Dict[str, datetime] = {}

# Cache metrics (shared across modules)
cache_metrics = {"hits": 0, "misses": 0, "evictions": 0}


def generate_cache_key(data: str) -> str:
    """Generate a unique cache key using SHA-256 hash."""
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def cleanup_cache(cache_dir: Path, cache_index: Dict[str, datetime], max_age: timedelta):
    """Remove expired cache entries (both indexed and orphaned disk files) and enforce LRU."""
    import json as _json

    current_time = datetime.now()
    files_in_dir = {f.name.split(".")[0]: f for f in cache_dir.glob("*.cache")}

    to_remove = []
    for key, timestamp in list(cache_index.items()):
        path = files_in_dir.get(key)
        if path is None:
            to_remove.append(key)
            continue
        expired = current_time - timestamp > max_age
        if expired:
            # Honor a longer explicit expiry field written inside the entry so
            # reference results with a 24h TTL aren't prematurely evicted.
            try:
                raw = _json.loads(path.read_text(encoding="utf-8"))
                expiry_raw = raw.get("expiry")
                if expiry_raw and current_time < datetime.fromisoformat(expiry_raw):
                    expired = False
            except Exception:
                pass
        if expired:
            to_remove.append(key)
            path.unlink(missing_ok=True)
            files_in_dir.pop(key, None)

    for key in to_remove:
        cache_index.pop(key, None)
        cache_metrics["evictions"] += 1

    # Reap stale unindexed files left on disk across process restarts (bounded scan).
    reaped = 0
    for key, path in list(files_in_dir.items()):
        if key in cache_index:
            continue
        if reaped >= 100:
            break
        try:
            mtime = datetime.fromtimestamp(path.stat().st_mtime)
            if current_time - mtime > max_age:
                should_delete = True
                try:
                    raw = _json.loads(path.read_text(encoding="utf-8"))
                    expiry_raw = raw.get("expiry")
                    if expiry_raw and current_time < datetime.fromisoformat(expiry_raw):
                        should_delete = False
                except Exception:
                    pass
                if should_delete:
                    path.unlink(missing_ok=True)
                    cache_metrics["evictions"] += 1
                    reaped += 1
        except OSError:
            continue

    if len(cache_index) > CACHE_MAX_ENTRIES:
        sorted_items = sorted(cache_index.items(), key=lambda x: x[1])
        excess_count = len(cache_index) - CACHE_MAX_ENTRIES
        for key, _ in sorted_items[:excess_count]:
            cache_index.pop(key, None)
            cache_file = cache_dir / f"{key}.cache"
            cache_file.unlink(missing_ok=True)
            cache_metrics["evictions"] += 1

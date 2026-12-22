"""Append-only JSONL manifest (done-set resume, torn-line tolerant) and
atomic per-shard metrics JSON.

Also maintains a per-shard ``done_cache.json`` so respawning workers /
supervisor polls do not re-parse the whole growing ``manifest.jsonl`` on
every restart: the cache stores the done/failed index sets together with
the manifest byte offset they reflect, and a load only parses the appended
tail past that offset (complete lines only). The manifest itself remains
the source of truth and is appended to identically; an invalid, stale or
oversized cache transparently falls back to a full parse.
"""
import json
import os
import tempfile
import time


def shard_dir(render_root, pass_id, shard_key):
    return render_root / f"pass{pass_id}" / shard_key


def manifest_path(render_root, pass_id, shard_key):
    return shard_dir(render_root, pass_id, shard_key) / "manifest.jsonl"


def metrics_path(render_root, pass_id, shard_key):
    return shard_dir(render_root, pass_id, shard_key) / "metrics.json"


def done_cache_path(manifest_file):
    return manifest_file.with_name("done_cache.json")


def _read_records(path):
    records = []
    if not path.exists():
        return records
    with open(path, 'r', encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # torn final line from a killed writer
    return records


def _consume_records(path, start_offset, status_by_index, latest_full=None,
                     error_by_index=None):
    """Apply manifest records from ``start_offset`` onward into
    ``status_by_index`` (index -> latest status), latest-wins. Only complete
    (newline-terminated) lines are consumed; a trailing torn line is left
    unconsumed so a later load can pick it up once completed. Returns the
    new offset (byte position just past the last complete line). If
    ``error_by_index`` is given it tracks the latest failure error per
    failed index (used to identify deterministic silent failures)."""
    offset = start_offset
    if not path.exists():
        return offset
    with open(path, 'rb') as fh:
        fh.seek(start_offset)
        for raw in fh:
            if not raw.endswith(b'\n'):
                break  # torn final line from a killed writer: do not consume
            offset += len(raw)
            line = raw.strip()
            if not line:
                continue
            try:
                rec = json.loads(line.decode('utf-8'))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue  # corrupt complete line: consumed but skipped
            if not isinstance(rec, dict) or 'index' not in rec or 'status' not in rec:
                continue
            status_by_index[rec['index']] = rec['status']
            if error_by_index is not None:
                if rec['status'] == 'failed':
                    error_by_index[rec['index']] = rec.get('error')
                else:
                    error_by_index.pop(rec['index'], None)
            if latest_full is not None:
                latest_full[rec['index']] = rec
    return offset


def _sets_from_status(status_by_index):
    done = {idx for idx, st in status_by_index.items() if st == 'done'}
    failed = {idx for idx, st in status_by_index.items() if st == 'failed'}
    return done, failed


def _load_done_cache(cache_path):
    """Return (offset, done, failed) from done_cache.json, or None if the
    cache is missing/corrupt/malformed (caller then does a full parse)."""
    try:
        with open(cache_path, 'r', encoding='utf-8') as fh:
            data = json.load(fh)
        if data.get('version') != 1:
            return None
        offset = int(data['offset'])
        done = {int(i) for i in data['done']}
        failed = {int(i) for i in data['failed']}
        if offset < 0 or done & failed:
            return None
        return offset, done, failed
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _save_done_cache(cache_path, offset, done, failed):
    """Atomically persist the done-set cache (tmp file + os.replace). The
    (offset, sets) pair always describes the same manifest prefix, so even
    a racing stale writer can only regress to an older valid prefix."""
    payload = {"version": 1, "offset": int(offset),
               "done": sorted(done), "failed": sorted(failed)}
    os.makedirs(os.path.dirname(str(cache_path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(str(cache_path)),
                               suffix=".tmp.json")
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, cache_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_done_set(path, use_cache=True, update_cache=True, full_latest=False):
    """Indices whose latest record is ``done`` (wav existence checked by caller).

    Hot path (default): done/failed come from the persistent done_cache
    hashmap plus a tail-parse of any manifest records appended since the
    cache was written, so a respawn is O(cache + new records) instead of
    O(whole manifest). ``latest`` then carries only {index, status} per
    index. With ``full_latest=True`` (offline verify) the manifest is
    parsed in full and ``latest`` holds the complete latest records,
    exactly as before. ``update_cache=False`` makes the load read-only
    (supervisor/status polls must not race the shard writer's cache).
    """
    if not path.exists():
        return set(), set(), {}
    cache_path = done_cache_path(path)
    cached = _load_done_cache(cache_path) if (use_cache and not full_latest) else None
    if cached is not None:
        offset, done, failed = cached
        try:
            size = path.stat().st_size
        except OSError:
            size = None
        if size is not None and offset <= size:
            status_by_index = {i: 'done' for i in done}
            status_by_index.update({i: 'failed' for i in failed})
            new_offset = _consume_records(path, offset, status_by_index)
            done, failed = _sets_from_status(status_by_index)
            if update_cache and new_offset != offset:
                _save_done_cache(cache_path, new_offset, done, failed)
            latest = {i: {"index": i, "status": st}
                      for i, st in status_by_index.items()}
            return done, failed, latest
        # Cache offset beyond EOF: manifest was truncated/replaced; fall
        # through to a full parse rather than trusting the cache.
    status_by_index = {}
    latest_full = {} if full_latest else None
    offset = _consume_records(path, 0, status_by_index, latest_full)
    done, failed = _sets_from_status(status_by_index)
    if use_cache and update_cache:
        _save_done_cache(cache_path, offset, done, failed)
    if full_latest:
        return done, failed, latest_full
    latest = {i: {"index": i, "status": st}
              for i, st in status_by_index.items()}
    return done, failed, latest


def append_record(path, record):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    line = json.dumps(record, sort_keys=True) + "\n"
    with open(path, 'a', encoding='utf-8') as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


def write_metrics_atomic(path, metrics):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    metrics = dict(metrics)
    metrics['updated'] = time.time()
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(str(path)), suffix=".tmp.json")
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as fh:
            json.dump(metrics, fh, indent=1, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return metrics


def read_metrics(path):
    if not path.exists():
        return None
    try:
        return json.load(open(path, 'r', encoding='utf-8'))
    except (json.JSONDecodeError, OSError):
        return None


def shard_records(render_root, pass_id, shard_key):
    return _read_records(manifest_path(render_root, pass_id, shard_key))

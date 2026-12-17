#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import json
import shutil
import subprocess
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo


BASE_DIR = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
TIMEZONE = ZoneInfo("Asia/Shanghai")
API_QUERY = """
import json, os, sys, urllib.request
request = urllib.request.Request(
    'http://127.0.0.1' + sys.argv[1],
    headers={'Authorization': 'Bearer ' + os.environ['CHATGPT2API_AUTH_KEY']},
)
with urllib.request.urlopen(request, timeout=180) as response:
    data = json.load(response)
if sys.argv[1] == '/api/settings':
    print(json.dumps({'mode': data['config']['image_storage']['mode']}))
else:
    print(json.dumps({'remaining_images': len(data['items'])}))
"""


def query_api(container: str, endpoint: str) -> dict:
    result = subprocess.run(
        ["docker", "exec", container, "python", "-c", API_QUERY, endpoint],
        check=True, capture_output=True, text=True, timeout=200,
    )
    return json.loads(result.stdout)


def image_date(path: Path, root: Path) -> date:
    parts = path.relative_to(root).parts
    if len(parts) >= 4:
        try:
            return date(int(parts[0]), int(parts[1]), int(parts[2]))
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime, TIMEZONE).date()


def cleanup_files(
    data_dir: Path,
    through: date | None,
    dry_run: bool = False,
    target_free_bytes: int | None = None,
    current_free_bytes: int | None = None,
) -> dict:
    root = data_dir / "images"
    thumbnails = data_dir / "image_thumbnails"
    if root.is_symlink() or thumbnails.is_symlink():
        raise ValueError("Image directories must not be symlinks")
    targets = []
    for path in root.rglob("*"):
        if path.is_symlink() or not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            if through is None or image_date(path, root) <= through:
                targets.append(path)
        except FileNotFoundError:
            continue

    if target_free_bytes is not None:
        if current_free_bytes is None:
            current_free_bytes = shutil.disk_usage(root).free
        selected = []
        candidates = []
        for path in targets:
            try:
                stat = path.stat()
            except FileNotFoundError:
                continue
            candidates.append((stat.st_mtime, stat.st_size, path))
        projected_free = current_free_bytes
        for _, size, path in sorted(candidates):
            if projected_free >= target_free_bytes:
                break
            projected_free += size
            selected.append(path)
        targets = selected

    removed = thumbnails_removed = freed_bytes = 0
    for path in targets:
        try:
            size = path.stat().st_size
            if not dry_run:
                path.unlink()
        except FileNotFoundError:
            continue
        removed += 1
        freed_bytes += size
        rel = path.relative_to(root)
        for thumbnail in (thumbnails / rel, thumbnails / (rel.as_posix() + ".png")):
            if thumbnail.is_file() and not thumbnail.is_symlink():
                if not dry_run:
                    thumbnail.unlink(missing_ok=True)
                thumbnails_removed += 1

    # Include orphaned thumbnails, but preserve those belonging to newer images.
    for thumbnail in thumbnails.rglob("*"):
        if thumbnail.is_symlink() or not thumbnail.is_file():
            continue
        rel = thumbnail.relative_to(thumbnails)
        sources = [root / rel]
        if rel.as_posix().endswith(".png"):
            sources.append(root / rel.as_posix()[:-4])
        if any(source.is_file() for source in sources):
            continue
        if not dry_run:
            thumbnail.unlink(missing_ok=True)
            thumbnails_removed += 1

    if not dry_run:
        for directory in (root, thumbnails):
            for path in sorted(directory.rglob("*"), key=lambda p: len(p.parts), reverse=True):
                if path.is_dir() and not path.is_symlink():
                    try:
                        path.rmdir()
                    except OSError:
                        pass
    return {"removed": removed, "thumbnails_removed": thumbnails_removed, "freed_bytes": freed_bytes}


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean local generated images and refresh the live index")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all", action="store_true", help="Delete every existing generated image")
    scope.add_argument("--through", type=date.fromisoformat, help="Inclusive gallery date, YYYY-MM-DD")
    scope.add_argument("--min-free-gib", type=int, help="Prune oldest images when free space falls below this")
    parser.add_argument("--target-free-gib", type=int, help="Free space to restore after pruning")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--container", default="chatgpt2api")
    args = parser.parse_args()
    if args.min_free_gib is not None:
        if args.min_free_gib <= 0 or args.target_free_gib is None or args.target_free_gib <= args.min_free_gib:
            parser.error("--target-free-gib must exceed positive --min-free-gib")
    elif args.target_free_gib is not None:
        parser.error("--target-free-gib requires --min-free-gib")
    data_dir = BASE_DIR / "data"
    with (data_dir / ".image-cleanup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if query_api(args.container, "/api/settings")["mode"] != "local":
            raise ValueError("This job requires local image storage; review the job before switching storage modes")
        if args.min_free_gib is None:
            result = cleanup_files(data_dir, args.through, args.dry_run)
        else:
            current_free = shutil.disk_usage(data_dir).free
            minimum = args.min_free_gib * 1024 ** 3
            target = args.target_free_gib * 1024 ** 3
            result = (
                cleanup_files(data_dir, None, args.dry_run, target, current_free)
                if current_free < minimum else
                {"removed": 0, "thumbnails_removed": 0, "freed_bytes": 0}
            )
            result.update({"min_free_bytes": minimum, "target_free_bytes": target})
        if not args.dry_run and (args.min_free_gib is None or result["removed"]):
            # Reconciliation runs inside the application with its own index lock.
            result.update(query_api(args.container, "/api/images"))
        result["free_bytes"] = shutil.disk_usage(data_dir).free
        print(json.dumps({
            "event": "daily_image_cleanup", "time": datetime.now(TIMEZONE).isoformat(),
            "scope": "all" if args.all else (
                f"through {args.through}" if args.through else "free_space"
            ),
            "dry_run": args.dry_run, **result,
        }), flush=True)


if __name__ == "__main__":
    main()

"""Export a local, reviewable release candidate without Git operations."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ("phase2-seed-42", "phase3-seed-42", "phase4-seed-42", "phase5-seed-42",
           "phase6-seed-42", "phase7-seed-42-v2")
TEXT = {".md", ".json", ".jsonl", ".csv", ".txt", ".xml", ".py", ".sh", ".ts", ".tsx",
        ".css", ".mjs", ".in", ".lock", ".ini", ".svg"}
SKIP = {"__pycache__", "node_modules", ".next", ".pytest_cache", "test-results",
        "playwright-report", ".git", ".DS_Store"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replace", action="store_true", help="Replace a previously generated candidate")
    args = parser.parse_args()
    dest = ROOT / "release_candidate/QuantumML-Lab"
    marker = dest / ".release-manifest.json"
    if dest.exists():
        if not args.replace or not marker.is_file():
            raise SystemExit("Candidate exists. Use --replace only for a previously generated candidate.")
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    files = [p for p in ROOT.iterdir() if p.is_file() and
             (p.suffix in {".md", ".py", ".sh", ".in", ".lock", ".ini"} or
              p.name in {".gitignore", ".python-version"})]
    for name in ("src", "api", "tests", "frontend", "docs", "scripts"):
        files.extend(p for p in (ROOT / name).rglob("*") if p.is_file())
    for name in RESULTS:
        files.extend(p for p in (ROOT / "results" / name).rglob("*") if p.is_file())
    (dest / "results").mkdir()
    for src in sorted(set(files)):
        rel = src.relative_to(ROOT)
        if src.is_symlink() or any(part in SKIP for part in rel.parts):
            continue
        if src.suffix in {".log", ".pyc", ".tsbuildinfo", ".pem", ".key"} or src.name.startswith(".env"):
            continue
        if rel.parts[0] == "frontend" and src.suffix not in TEXT and src.name != "package-lock.json":
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix in TEXT or src.name == ".gitignore":
            content = src.read_text()
            content = content.replace(str(ROOT), ".").replace(str(Path.home()), "~")
            if src.name == ".gitignore":
                exceptions = "".join(f"!results/{name}/\n!results/{name}/**\n" for name in RESULTS)
                content = content.replace("!results/.gitkeep\n", "!results/.gitkeep\n" + exceptions)
            target.write_text(content)
            shutil.copymode(src, target)
        else:
            shutil.copy2(src, target)
    manifest = {}
    for p in sorted(dest.rglob("*")):
        if p.is_file():
            manifest[str(p.relative_to(dest))] = dict(
                bytes=p.stat().st_size, sha256=hashlib.file_digest(p.open("rb"), "sha256").hexdigest())
    marker.write_text(json.dumps(dict(version="1.0.0-proposed", files=manifest), indent=2) + "\n")
    print(f"Exported {len(manifest)} files to {dest.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

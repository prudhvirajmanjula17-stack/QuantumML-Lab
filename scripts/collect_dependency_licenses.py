"""Inventory installed Python and locked npm license metadata for review."""
import importlib.metadata as metadata
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    python = []
    for line in (ROOT / "requirements-app.lock").read_text().splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([^\s]+)", line)
        if not match:
            continue
        name, version = match.groups()
        dist = metadata.metadata(name)
        expression = dist.get("License-Expression")
        classifiers = [x for x in dist.get_all("Classifier", []) if x.startswith("License ::")]
        legacy = (dist.get("License") or "").strip()
        license_name = expression or (legacy if legacy and len(legacy) < 100 and "\n" not in legacy else None)
        python.append(dict(name=name, version=version, license=license_name, classifiers=classifiers))
    lock = json.loads((ROOT / "frontend/package-lock.json").read_text())
    npm = []
    for path, info in lock["packages"].items():
        if path and "version" in info:
            npm.append(dict(name=path.rsplit("node_modules/", 1)[-1],
                            version=info["version"], license=info.get("license")))
    out = dict(note="Metadata inventory. Review upstream license and NOTICE files before redistribution.",
               python=python, npm=npm)
    dest = ROOT / "docs/phase10/dependency-licenses.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Inventoried {len(python)} Python and {len(npm)} npm packages.")


if __name__ == "__main__":
    main()

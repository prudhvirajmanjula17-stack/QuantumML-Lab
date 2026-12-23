"""Record actual pytest results from a JUnit report produced by the full suite."""
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET
import json
root=Path(__file__).resolve().parent
cases=ET.parse(root/"local_runs/phase8-pytest.xml").getroot().iter("testcase")
groups={"scientific":{"passed":0,"failed":0,"skipped":0},"api":{"passed":0,"failed":0,"skipped":0}}
for case in cases:
    group=groups["api" if "test_app_api" in case.get("classname","") else "scientific"]
    state="failed" if case.find("failure") is not None or case.find("error") is not None else "skipped" if case.find("skipped") is not None else "passed"
    group[state]+=1
out={**groups["scientific"],"status":"passed" if not any(g["failed"] for g in groups.values()) else "failed",
     "verified_at":datetime.now(timezone.utc).isoformat(),"api":groups["api"]}
(root/"api/verification.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out,indent=2))

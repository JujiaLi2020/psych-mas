import hashlib
import json
import zipfile
from pathlib import Path
from streamlit.testing.v1 import AppTest
from psymas_ui.app_config import APP_VERSION, DEMO_EVALUATED_SNAPSHOT_PATH as archive
from psymas_ui.run_store import get_run_store

demo = AppTest.from_file("/app/ui.py", default_timeout=75)
demo.query_params["scenario_select"] = "C"
demo.run(timeout=75)
errors = [str(x.value) for x in demo.exception] + [str(x.value) for x in demo.error]
assert not errors, errors
assert demo.session_state["demo_evaluated_snapshot_loaded"]
assert demo.session_state["detect_job_status"] == "done"
assert demo.session_state["forensic_result"]
rows = len(get_run_store().load_table("master_results"))
assert rows == 500, rows
with zipfile.ZipFile(archive) as z:
    manifest = json.loads(z.read("manifest.json"))
generated = manifest.get("generation_software_version") or manifest["software_version"]
from psymas_ui.run_snapshot import snapshot_supports_version
assert generated == "0.7.7" and APP_VERSION == "0.7.8"
assert not snapshot_supports_version(b"unrelated", manifest, APP_VERSION)
print("Demo route OK; version", APP_VERSION, "generation", generated, "rows", rows, "sha256", hashlib.sha256(archive.read_bytes()).hexdigest())

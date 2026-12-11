import base64
import csv
import hashlib
from importlib import metadata
from pathlib import Path
from shutil import copyfile

dist = metadata.distribution("psych-mas")
record = next(dist.locate_file(f) for f in dist.files if f.name == "RECORD" and ".dist-info" in str(f))
with record.open(newline="") as infile:
    rows = list(csv.reader(infile))
updated = set()
for row in rows:
    if row[0] in ("ui.py", "psymas_ui/run_snapshot.py"):
        source = Path("/app") / row[0]
        copyfile(source, dist.locate_file(row[0]))
        data = source.read_bytes()
        row[1] = "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
        row[2] = str(len(data))
        updated.add(row[0])
assert len(updated) == 2
with record.open("w", newline="") as output:
    csv.writer(output).writerows(rows)

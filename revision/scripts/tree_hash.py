"""Print an EOL-normalised md5 of every .py file under a folder (to compare the laptop repo with the server copy)."""
import hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
for p in sorted(root.rglob("*.py")):
    if "__pycache__" in p.parts:
        continue
    h = hashlib.md5(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:10]
    print(h, p.relative_to(root).as_posix())

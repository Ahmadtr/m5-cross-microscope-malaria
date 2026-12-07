"""Write the BBBC041 80/10/10 split (image file names per part) as plain text lists, for the public repository."""
import sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])  # src = data/yolo/BBBC_r, dst = output folder
dst.mkdir(parents=True, exist_ok=True)
for part in ("train", "val", "samtest"):
    names = sorted(p.name for p in (src / "images" / part).iterdir())
    (dst / f"bbbc041_80_10_10_{part}.txt").write_text("\n".join(names) + "\n")
    print(part, len(names))

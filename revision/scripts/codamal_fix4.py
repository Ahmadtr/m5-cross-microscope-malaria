"""CodaMal fix 4 (400x only): the paired loader expects an LCM image for every HCM training image, but the public
M5 release has LCM training images for only 356 of the 837 HCM fields at 400x. Where the LCM pair is missing, the HCM
image itself is used as its pair (its contrastive term then compares an image with itself). At 1000x every pair
exists, so this changes nothing there."""
from pathlib import Path
f = Path(r"D:\Ahmad Tarawneh\M5_Malaria_DG\codamal\CodaMal\utils\dataloaders_contrastive.py")
t = f.read_text()
old = "        self.im_files_lcm = [x.replace('/HCM/','/LCM/').replace('\\\\HCM\\\\', '\\\\LCM\\\\').replace('HCM_', '') for x in self.im_files]\n"
new = old + "        self.im_files_lcm = [l if os.path.exists(l) else h for h, l in zip(self.im_files, self.im_files_lcm)]  # fix 4: missing 400x pairs\n"
if "fix 4" in t:
    print("fix 4 already applied")
else:
    assert t.count(old) == 1, "pattern not found"
    f.write_text(t.replace(old, new)); print("fix 4 applied")
    log = f.parent.parent / "FIXES_APPLIED.txt"
    with open(log, "a") as fh: fh.write("fix 4: utils/dataloaders_contrastive.py - use the HCM image as its own pair where the LCM pair is missing (400x)\n")

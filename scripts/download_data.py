"""Download the standard SR benchmark and training images into ./data.

* Test sets (HR images): Set5, Set14, BSD100, Urban100 from the
  SelfExSR repository (Huang et al., CVPR 2015) on GitHub.
* Training set: the 200 BSDS500 *train* images (disjoint from BSD100,
  which is the BSDS300 test split).

Only ``git`` is required; files are fetched with sparse checkouts.

    python scripts/download_data.py            # everything
    python scripts/download_data.py --sets Set5 Set14
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST_SETS = ["Set5", "Set14", "BSD100", "Urban100"]


def sparse_clone(url: str, patterns: list[str], dst: Path) -> None:
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dst)],
        check=True,
    )
    subprocess.run(["git", "-C", str(dst), "sparse-checkout", "set", "--no-cone", *patterns], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="*", default=TEST_SETS)
    ap.add_argument("--no-train", action="store_true", help="skip the BSDS500 training images")
    ap.add_argument("--out", type=Path, default=ROOT / "data")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if args.sets:
            src = tmp / "SelfExSR"
            pats = [f"data/{s}/image_SRF_4/*HR*" for s in args.sets]
            sparse_clone("https://github.com/jbhuang0604/SelfExSR.git", pats, src)
            for s in args.sets:
                dst = args.out / "test" / s
                dst.mkdir(parents=True, exist_ok=True)
                for f in sorted((src / "data" / s / "image_SRF_4").glob("*HR*.png")):
                    name = f.name.split("_SRF_")[0] + ".png"  # img_001_SRF_4_HR.png -> img_001.png
                    shutil.copy(f, dst / name)
                print(f"{s}: {len(list(dst.glob('*.png')))} images -> {dst}")

        if not args.no_train:
            src = tmp / "BSDS500"
            sparse_clone("https://github.com/BIDS/BSDS500.git", ["BSDS500/data/images/train/*.jpg"], src)
            dst = args.out / "train" / "BSDS200"
            dst.mkdir(parents=True, exist_ok=True)
            for f in sorted((src / "BSDS500/data/images/train").glob("*.jpg")):
                shutil.copy(f, dst / f.name)
            print(f"BSDS200 (train): {len(list(dst.glob('*.jpg')))} images -> {dst}")


if __name__ == "__main__":
    main()

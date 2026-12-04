"""Download the open VerSe'19 (+ optional VerSe'20) CT data and the public fracture-grade / demographic tables.

Sources (all public, CC BY-SA 4.0):
  * CT + vertebra masks: https://github.com/anjany/verse  (s3.bonescreen.de mirrors)
  * Per-vertebra Genant grades + scanner type: Loeffler et al., Radiol Artif Intell 2020, Appendix E1
    (ryai190138_appendixe1.xlsx, fetched from Europe PMC supplementary files of PMC8082364)
  * Age / sex per subject: OSF project nqjyw, file verse_datasets_age_sex.xlsx
"""
import argparse
import io
import subprocess
import zipfile
from pathlib import Path

import requests

from common import RAW

S3 = "https://s3.bonescreen.de/public/VerSe-complete/"
V19 = ["dataset-verse19training.zip", "dataset-verse19validation.zip", "dataset-verse19test.zip"]
V20 = ["dataset-verse20training.zip"]   # unlabelled anatomy pool (subjects not in VerSe'19)
GRADES_SUPP = "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC8082364/supplementaryFiles"
AGESEX = "https://osf.io/download/depfb/"


def fetch(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        print("exists", dst.name)
        return
    print("downloading", url)
    # wget is resumable and robust for multi-GB files
    r = subprocess.run(["wget", "-q", "--show-progress", "-c", "-O", str(dst), url])
    if r.returncode != 0:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(dst, "wb") as f:
                for chunk in resp.iter_content(1 << 22):
                    f.write(chunk)


def unzip(z: Path, out: Path):
    flag = out / f".{z.stem}.done"
    if flag.exists():
        return
    print("extracting", z.name)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(out)
    flag.touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-verse20", action="store_true",
                    help="also fetch VerSe'20 (used as an UNLABELLED anatomy pool for diffusion pre-training)")
    a = ap.parse_args()

    (RAW / "zips").mkdir(parents=True, exist_ok=True)
    files = V19 + (V20 if a.with_verse20 else [])
    for f in files:
        z = RAW / "zips" / f
        if (RAW / "verse" / f".{z.stem}.done").exists():
            print("already extracted", f)
            continue
        fetch(S3 + f, z)
        unzip(z, RAW / "verse")
        z.unlink()  # free disk: the zips are ~51 GB in total

    # fracture grades (Appendix E1 of Loeffler et al. 2020)
    if not (RAW / "ryai190138_appendixe1.xlsx").exists():
        r = requests.get(GRADES_SUPP, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            zf.extract("ryai190138_appendixe1.xlsx", RAW)
    fetch(AGESEX, RAW / "verse_datasets_age_sex.xlsx")
    print("done ->", RAW)


if __name__ == "__main__":
    main()

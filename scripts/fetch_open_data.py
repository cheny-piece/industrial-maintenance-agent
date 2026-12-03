"""Download and verify the CC BY 4.0 Zenodo bearing feature CSV."""

import hashlib
import urllib.request
from pathlib import Path

from scripts.evaluate_open_data import DEFAULT_CSV, EXPECTED_MD5


URL = "https://zenodo.org/records/16842422/files/Machines_Data.csv?download=1"


def main() -> None:
    destination = Path(DEFAULT_CSV)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".download")
    try:
        with urllib.request.urlopen(URL, timeout=60) as response, temporary.open("wb") as output:
            digest = hashlib.md5()
            while block := response.read(1024 * 1024):
                digest.update(block)
                output.write(block)
        if digest.hexdigest() != EXPECTED_MD5:
            raise ValueError("下载文件 MD5 与 Zenodo 官方公布值不一致")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(destination)


if __name__ == "__main__":
    main()

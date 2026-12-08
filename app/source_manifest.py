"""Checksums published with Zenodo record 22109737."""

from hashlib import md5
from pathlib import Path


TAPER_SOURCE_URL = "https://zenodo.org/records/22109737"

TAPER_MD5 = {
    "H_Trail_1_at_1100_rpm.xlsx": "6816bb6d20bab929440356591c1fab33",
    "H_Trail_2_at_1100_rpm.xlsx": "ddb67cba46145a61ed61c31c5c60c997",
    "F1_trail1_1100_rpm.xlsx": "9d8dc78b1a9a24820c22074cc7d4eb0a",
    "F1_trail2_1100_rpm.xlsx": "ce47ef795eb5457af65600f10ebb388d",
    "H_Trail_1_at_1300_rpm.xlsx": "5a3c3edb2a44e2c18ef2742797ff8c4f",
    "H_Trail_2_at_1300_rpm.xlsx": "9ed68998d8a65bebfdc71b0f6163fa0d",
    "F1_trail1_1300_rpm.xlsx": "fc8431434da444201bfd3257a7dc905b",
    "F1_trail2_1300_rpm.xlsx": "15558eb805ac0cdc632a6e502f87dfa8",
    "H_Trail_2_at_1500_rpm.xlsx": "9ed68998d8a65bebfdc71b0f6163fa0d",
}


def verify_taper_file(path: Path) -> None:
    expected = TAPER_MD5.get(path.name)
    if expected is None:
        raise ValueError(f"未登记的 VIT 原始文件：{path.name}")
    digest = md5()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path.name} 与 Zenodo 官方 MD5 不符；请重新下载并校验")

"""Download the two NSL-KDD research CSVs into archive/ and verify byte identity."""
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from urllib.parse import quote
import shutil

TARGET = Path(__file__).resolve().parents[1] / "archive"
BASE = "https://raw.githubusercontent.com/Jehuty4949/NSL_KDD/27bbbdf5c5cccf9970b8b6037a0f19dc09c5a0a9/"
HASHES = {
    "KDDTrain+.txt": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
    "KDDTest+.txt": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
}


def fetch(target=TARGET):
    target.mkdir(exist_ok=True, parents=True)
    for name, expected in HASHES.items():
        dest = target / name
        if dest.exists():
            if sha256(dest.read_bytes()).hexdigest() == expected:
                continue
            if dest.read_bytes().strip() != b"404: Not Found":
                raise ValueError(f"Existing data differs from pinned release: {dest}. Preserve it before replacing.")
        with NamedTemporaryFile(dir=target, delete=False) as f:
            temp = Path(f.name)
        try:
            with urlopen(BASE + quote(name), timeout=60) as src, temp.open("wb") as out:
                shutil.copyfileobj(src, out)
            if sha256(temp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"Digest mismatch: {name}")
            temp.replace(dest)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    fetch()
    print(f"Verified both splits in {TARGET}")

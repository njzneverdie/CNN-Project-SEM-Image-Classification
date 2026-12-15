"""Fetch only the two original NFFA archives. Never unpack untrusted tar paths."""
import hashlib
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

ARCHIVES = {
    "Films_Coated_Surface": ("7cadca65719817ec3f79753436fce23e", 308),
    "Porous_Sponge": ("0ec984f105d030cf0dad29191c470d59", 171),
}


def download(root, category, expected, count):
    destination = root / category
    if destination.exists():
        raise FileExistsError(f"Use a fresh destination or use existing data directly: {destination}")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        archive = Path(tmp) / "data.tar"
        url = f"https://b2share.eudat.eu/api/records/qtq9v-ys023/files/{category}.tar/content"
        print("Fetching", url, flush=True)
        with urlopen(url, timeout=120) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with archive.open("rb") as src:
            if hashlib.file_digest(src, "md5").hexdigest() != expected:
                raise ValueError(f"Archive checksum mismatch for {category}")
        folder = Path(tmp) / category
        folder.mkdir()
        with tarfile.open(archive) as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name.endswith(".jpg") and not name.startswith("."):
                    with tar.extractfile(member) as src, (folder / name).open("xb") as dst:
                        shutil.copyfileobj(src, dst)
        if len(list(folder.iterdir())) != count:
            raise ValueError("Unexpected image count")
        folder.rename(destination)
        print(category, count, "verified", flush=True)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True, parents=True)
    for name, (checksum, count) in ARCHIVES.items():
        download(root, name, checksum, count)

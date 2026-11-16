"""Restore the pinned upstream snapshot and Go1 assets without network access."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def prepare(destination):
    manifest = json.loads((ROOT / "vendor/manifest.json").read_text())
    hashes = json.loads((ROOT / "evidence/source_manifest.json").read_text())["sha256"]
    archive = ROOT / "vendor" / manifest["archive"]
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("Source archive checksum mismatch")
    with zipfile.ZipFile(archive) as z:
        if set(z.namelist()) != set(hashes):
            raise ValueError("Source archive file list mismatch")
        # Validate everything before creating or changing files. Existing local
        # edits are preserved: a differing file makes this command fail.
        for relative, expected in hashes.items():
            name = PurePosixPath(relative)
            if name.is_absolute() or ".." in name.parts:
                raise ValueError(f"Invalid archive path: {relative}")
            if hashlib.sha256(z.read(relative)).hexdigest() != expected:
                raise ValueError(f"Source checksum mismatch: {relative}")
            target = destination / relative
            if (
                target.exists()
                and hashlib.sha256(target.read_bytes()).hexdigest() != expected
            ):
                raise FileExistsError(
                    f"Local change preserved; restore or move this file first: {target}"
                )
        for relative in hashes:
            target = destination / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(relative))
    print(f"Verified {len(hashes)} files: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "source")
    args = parser.parse_args()
    prepare(args.destination.resolve())


if __name__ == "__main__":
    main()

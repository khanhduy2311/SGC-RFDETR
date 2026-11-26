"""Verify official downloaded ZIPs and extract their two different directory layouts."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import shutil
import stat
import zipfile
import zlib
from pathlib import Path, PurePosixPath

SOURCES = {
    "VisDrone2019-DET-train": (6471, "1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn"),
    "VisDrone2019-DET-val": (548, "1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59"),
    "VisDrone2019-DET-test-dev": (1610, "1PFdW_VFSCfZ_sTSZAGjQdifF_Xd5mf0V"),
}


def extract_one(name: str, downloads: Path, raw: Path) -> dict:
    """Check counts, path safety and CRC while copying each archive member exactly once."""
    expected, drive_id = SOURCES[name]
    archive_path, destination = downloads / f"{name}.zip", raw / name
    reuse = destination.exists()
    if reuse and (destination / "EXTRACTION_INCOMPLETE.json").exists():
        raise FileExistsError(f"Raw split is still extracting or incomplete: {name}")
    digest = hashlib.sha256()
    with archive_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    with zipfile.ZipFile(archive_path) as archive:
        members, metadata_files = [], []
        for info in archive.infolist():
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename:
                raise ValueError("Unsafe archive path")
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError("Dataset ZIP must not contain symlinks")
            # Train/val have an enclosing directory; the official test-dev ZIP does not.
            if path.parts and path.parts[0] == name:
                path = PurePosixPath(*path.parts[1:])
            if info.is_dir():
                continue
            if path.name == ".DS_Store":
                archive.read(info)  # Also verify the CRC of the publisher's macOS metadata.
                metadata_files.append(info.filename)
                continue
            if not path.parts or path.parts[0] not in {"images", "annotations"}:
                raise ValueError(f"Unexpected archive member: {info.filename}")
            members.append((info, path))
        paths = [path.as_posix() for _, path in members]
        if len(paths) != len(set(paths)):
            raise ValueError("Duplicate members in ZIP")
        images = {p.stem for _, p in members if p.parts[0] == "images" and p.suffix.lower() == ".jpg"}
        labels = {p.stem for _, p in members if p.parts[0] == "annotations" and p.suffix == ".txt"}
        if len(images) != expected or images != labels or len(members) != expected * 2:
            raise ValueError(f"{name}: unexpected image/annotation counts")
        marker = destination / "EXTRACTION_INCOMPLETE.json"
        if not reuse:
            destination.mkdir(parents=True)
            (destination / "images").mkdir()
            (destination / "annotations").mkdir()
            marker.write_text(json.dumps({"archive": archive_path.name}))
        for index, (info, relative) in enumerate(members, 1):
            target = destination / relative
            if reuse:
                if not target.is_file() or target.stat().st_size != info.file_size:
                    raise ValueError(f"Existing extracted file is missing/changed: {relative}")
                checksum = 0
                with target.open("rb") as source:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        checksum = zlib.crc32(block, checksum)
                if checksum != info.CRC:
                    raise ValueError(f"Existing extracted file CRC differs: {relative}")
            else:
                with archive.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
            if index % 1000 == 0:
                print(f"{name}: extracted and CRC-checked {index}/{len(members)} files", flush=True)
        if not reuse:
            marker.unlink()
    result = {
        "archive": archive_path.name,
        "source_url": f"https://drive.google.com/file/d/{drive_id}/view",
        "bytes": archive_path.stat().st_size,
        "sha256": digest.hexdigest(),
        "images": len(images),
        "annotations": len(labels),
        "all_zip_member_crc_verified": True,
        "non_dataset_metadata": metadata_files,
        "existing_extraction_reverified": reuse,
    }
    print(f"{name}: complete ({expected} images + {expected} annotations)", flush=True)
    return result


def main() -> None:
    """Extract three independent splits, then record acquisition provenance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downloads", type=Path, default=Path("data/downloads"))
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--splits", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = parser.parse_args()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(lambda name: extract_one(name, args.downloads, args.raw), args.splits))
    manifest = {
        "source_catalog": "https://github.com/VisDrone/VisDrone-Dataset",
        "verified_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "archives": records,
        "total_images": sum(row["images"] for row in records),
        "note": "SHA256 records the acquired official downloads; CRC verifies ZIP integrity.",
    }
    filename = "manifest.json" if set(args.splits) == set(SOURCES) else "partial_manifest.json"
    (args.downloads / filename).write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"total_images": manifest["total_images"], "complete": True}))


if __name__ == "__main__":
    main()

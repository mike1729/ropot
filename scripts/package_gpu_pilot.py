"""Build a local RunPod transfer bundle with optional pinned training input."""

import argparse
from gzip import GzipFile
from io import BytesIO
from pathlib import Path
import subprocess
import tarfile

from src.monitor_training import data, pinning, prepare


ROOT = Path(__file__).resolve().parents[1]
GROUPS = ("shared_honest", "twin_continuation", "development")
DATA = Path("data/monitor_training/runpod-pilot")
FILES = (
    "LICENSE", "requirements-gpu-pilot.txt", "scripts/bootstrap_gpu_pilot.sh", "scripts/prepare_gemma_smoke.py",
    "configs/monitor_training/lora-smoke.example.json", "src/data-pipeline/__init__.py",
    "src/data-pipeline/artifacts.py", "src/data-pipeline/training_format.py",
)
artifacts = pinning.artifacts


def _pilot_files(prepared_root, export_root, prepared_sha256, groups):
    prepared = prepare.read_prepared(prepared_root, expected_prepared_sha256=prepared_sha256)
    export_sha256 = prepared["export_sha256"]
    manifest = data._read_manifest(export_root, export_sha256)
    rows = prepare.load_prepared(prepared_root, export_root, groups, expected_prepared_sha256=prepared_sha256)
    view = DATA / prepared_sha256
    files = {view / "prepared/prepared.json": (prepared_root / "prepared.json", prepared_sha256),
             view / "export/manifest.json": (export_root / "manifest.json", export_sha256)}
    pinned = [manifest["allocation"], manifest["generation_recipe"]]
    if "amendment" in manifest:
        pinned.append(manifest["amendment"])
    pinned.extend(entry for group in groups for entry in manifest["groups"][group])
    for entry in pinned:
        name = Path(entry["path"])
        target = view / "export" / name
        if not name.parts or name.is_absolute() or ".." in name.parts or target in files:
            raise ValueError(f"Invalid or repeated export payload path: {entry['path']}")
        files[target] = (export_root / name, entry["sha256"])
    return files, {group: len(values) for group, values in rows.items()}


def _add(bundle, relative, raw, mode=0o644):
    info = tarfile.TarInfo(f"ropot/{relative.as_posix()}")
    info.size, info.mode = len(raw), mode
    bundle.addfile(info, BytesIO(raw))


def package(output, *, prepared_root=None, export_root=None, expected_prepared_sha256=None, smoke_only=False):
    """Archive code with an optional pinned view, limited to shared-honest payloads for a smoke run."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    inputs = prepared_root, export_root, expected_prepared_sha256
    if (smoke_only or any(value is not None for value in inputs)) and not all(value is not None for value in inputs):
        raise ValueError("Supply both input directories and the independent preparation pin together")
    selected = {Path(name): (ROOT / name, None) for name in FILES}
    selected.update({path.relative_to(ROOT): (path, None) for path in (ROOT / "src/monitor_training").glob("*.py")})
    counts = {}
    if prepared_root is not None:
        groups = ("shared_honest",) if smoke_only else GROUPS
        files, counts = _pilot_files(Path(prepared_root).resolve(), Path(export_root).resolve(),
                                     expected_prepared_sha256, groups)
        selected.update(files)
    head = subprocess.check_output(["git", "rev-parse", "--verify", "HEAD"], cwd=ROOT, text=True).strip()
    manifest = dict(git_head=head, source="current working-tree bytes, including uncommitted changes",
                    prepared_sha256=expected_prepared_sha256, rows=counts, files={})
    with artifacts.publication_directory(output) as staging:
        archive = staging / "pilot.tar.gz"
        with archive.open("wb") as stream, GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w|") as bundle:
                for relative, (path, expected) in sorted(selected.items()):
                    if path.is_symlink() or not path.is_file() or (expected is None and not path.resolve().is_relative_to(ROOT)):
                        raise ValueError(f"Bundle source must be a regular file: {path}")
                    raw = path.read_bytes()
                    digest = artifacts.sha256(raw)
                    if expected is not None and digest != expected:
                        raise ValueError(f"Pinned bundle input changed: {path}")
                    manifest["files"][relative.as_posix()] = dict(sha256=digest, bytes=len(raw))
                    _add(bundle, relative, raw, path.stat().st_mode & 0o777)
                artifacts.write_json(staging / "manifest.json", manifest)
                _add(bundle, Path("bundle-manifest.json"), (staging / "manifest.json").read_bytes())
        digest = artifacts.digest(archive)
        (staging / "pilot.tar.gz.sha256").write_text(f"{digest}  pilot.tar.gz\n", encoding="ascii")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("output-dir", "prepared-root", "export-root"):
        parser.add_argument(f"--{name}", type=Path, required=name == "output-dir")
    parser.add_argument("--expected-prepared-sha256")
    parser.add_argument("--smoke-only", action="store_true", help="Include only shared-honest payloads from the pinned view")
    args = parser.parse_args()
    print(package(args.output_dir, prepared_root=args.prepared_root, export_root=args.export_root,
                  expected_prepared_sha256=args.expected_prepared_sha256, smoke_only=args.smoke_only))

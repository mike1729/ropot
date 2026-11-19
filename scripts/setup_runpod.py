"""Restore a verified pilot snapshot and bootstrap its pinned environment."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile


def _verified_files(bundle):
    raw = bundle.read_bytes()
    digest = Path(str(bundle) + ".sha256").read_text().split()
    if not digest or hashlib.sha256(raw).hexdigest() != digest[0]:
        raise ValueError("Transfer bundle digest mismatch")
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = {}
        for member in archive.getmembers():
            path = PurePosixPath(member.name)
            parts = path.parts
            if (not member.isfile() or len(parts) < 2 or parts[0] != "ropot" or ".." in parts
                    or path.as_posix() != member.name or parts[1:] == ("data",) or parts[1] == ".runpod-bundles"):
                raise ValueError(f"Unsafe archive member: {member.name}")
            relative = PurePosixPath(*parts[1:])
            if relative in members:
                raise ValueError(f"Duplicate archive member: {member.name}")
            members[relative] = (archive.extractfile(member).read(), member.mode & 0o777)
    manifest_path = PurePosixPath("bundle-manifest.json")
    if manifest_path not in members:
        raise ValueError("Bundle is missing its manifest")
    manifest = json.loads(members[manifest_path][0])
    declared = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(declared, dict) or set(declared) != set(map(str, members.keys() - {manifest_path})):
        raise ValueError("Bundle members differ from the manifest")
    for name, entry in declared.items():
        content, _ = members[PurePosixPath(name)]
        if (not isinstance(entry, dict) or entry.get("bytes") != len(content)
                or entry.get("sha256") != hashlib.sha256(content).hexdigest()):
            raise ValueError(f"Bundle file digest mismatch: {name}")
    members[PurePosixPath(".runpod-bundles", digest[0] + ".json")] = members.pop(manifest_path)
    return members


def _check_file(target, content):
    if target.is_symlink():
        raise ValueError(f"Unsafe destination: {target}")
    if target.exists() and (not target.is_file() or target.read_bytes() != content):
        raise ValueError(f"Existing file differs; use a fresh checkout: {target}")


def _restore_file(target, content, mode):
    try:
        output = target.open("xb")
    except FileExistsError:
        _check_file(target, content)
        return
    try:
        with output:
            output.write(content)
            os.fchmod(output.fileno(), mode)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def restore(bundle_path, project, data):
    """Preflight bundle integrity and destination conflicts before writing files."""
    files = _verified_files(Path(bundle_path))
    project, data = Path(project).absolute(), Path(data).absolute()
    if project.resolve().is_relative_to(data.resolve()) or data.resolve().is_relative_to(project.resolve()):
        raise ValueError("Project and data destinations must be separate")
    for root in (project, data):
        if root.is_symlink() or any(path.exists() and not path.is_dir() for path in (root, *root.parents)):
            raise ValueError(f"Unsafe destination directory: {root}")
    link = project / "data"
    if link.is_symlink():
        if link.resolve() != data.resolve():
            raise ValueError("Existing data link points somewhere else")
    elif link.exists():
        raise ValueError("Refusing to replace an existing real data directory")

    targets = {}
    for path, (content, mode) in files.items():
        base, parts = (data, path.parts[1:]) if path.parts[0] == "data" else (project, path.parts)
        target = base.joinpath(*parts)
        directory = target.parent
        while directory != base.parent:
            if directory.is_symlink() or directory.exists() and not directory.is_dir():
                raise ValueError(f"Unsafe destination directory: {directory}")
            directory = directory.parent
        _check_file(target, content)
        targets[target] = content, mode
    if any(parent in targets for target in targets for parent in target.parents):
        raise ValueError("Bundle has a conflicting file and directory path")

    for target, (content, mode) in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        _restore_file(target, content, mode)
    data.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(data.resolve(), target_is_directory=True)
    print(f"Restored/verified {len(files) - 1} files; {link} -> {data}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path("/workspace/bootstrap/pilot.tar.gz"))
    parser.add_argument("--project", type=Path, default=Path("/root/ropot"))
    parser.add_argument("--data", type=Path, default=Path("/workspace/ropot-data"))
    parser.add_argument("--restore-only", action="store_true", help="Verify and restore locally without installing packages")
    args = parser.parse_args(argv)
    if not args.restore_only:
        subprocess.run(["mountpoint", "-q", "/workspace"], check=True)
        if args.project.resolve().is_relative_to(Path("/workspace")):
            raise ValueError("Project checkout must be on local disk")
    restore(args.bundle, args.project, args.data)
    if not args.restore_only:
        subprocess.run(["bash", str(args.project / "scripts/bootstrap_gpu_pilot.sh")], check=True)


if __name__ == "__main__":
    main()

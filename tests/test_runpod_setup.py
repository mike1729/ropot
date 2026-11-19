"""Offline checks for the RunPod transfer-bundle restore."""

from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from scripts import setup_runpod


class RunPodSetupTests(unittest.TestCase):
    files = [("ropot/scripts/bootstrap_gpu_pilot.sh", b"#!/bin/bash\n", 0o755),
             ("ropot/data/monitor_training/pilot.json", b"{}\n", 0o644)]

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.project, self.data = root / "project", root / "data"
        self.bundle = root / "pilot.tar.gz"
        self.digest = root / "pilot.tar.gz.sha256"

    def make_bundle(self, entries=None, *, change_manifest=None, extra_members=()):
        entries = self.files if entries is None else entries
        declared = {name.removeprefix("ropot/"): dict(bytes=len(content), sha256=hashlib.sha256(content).hexdigest())
                    for name, content, _ in entries}
        if change_manifest is not None:
            change_manifest(declared)
        manifest = json.dumps(dict(files=declared)).encode()
        with tarfile.open(self.bundle, mode="w:gz") as archive:
            for name, content, mode in [*entries, ("ropot/bundle-manifest.json", manifest, 0o644)]:
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode = len(content), mode
                archive.addfile(entry, io.BytesIO(content))
            for entry in extra_members:
                archive.addfile(entry)
        self.write_digest()

    def write_digest(self):
        self.digest.write_text(f"{hashlib.sha256(self.bundle.read_bytes()).hexdigest()}  {self.bundle.name}\n")

    def restore(self):
        with redirect_stdout(io.StringIO()):
            setup_runpod.restore(self.bundle, self.project, self.data)

    def assert_unwritten(self):
        self.assertFalse(self.project.exists())
        self.assertFalse(self.data.exists())

    def test_restores_distinct_mount_and_reuses_verified_files(self):
        self.make_bundle()
        self.restore()
        script = self.project / "scripts" / "bootstrap_gpu_pilot.sh"
        self.assertEqual(script.read_bytes(), self.files[0][1])
        self.assertEqual(script.stat().st_mode & 0o777, 0o755)
        self.assertEqual((self.data / "monitor_training" / "pilot.json").read_bytes(), self.files[1][1])
        self.assertTrue((self.project / "data").is_symlink())
        self.assertEqual((self.project / "data").resolve(), self.data.resolve())
        pin = self.digest.read_text().split()[0]
        saved_manifest = self.project / ".runpod-bundles" / f"{pin}.json"
        with tarfile.open(self.bundle, mode="r:gz") as archive:
            self.assertEqual(saved_manifest.read_bytes(), archive.extractfile("ropot/bundle-manifest.json").read())
        (self.data / "saved").write_bytes(b"other run")
        self.restore()
        self.assertEqual((self.data / "saved").read_bytes(), b"other run")

    def test_invalid_bundle_or_member_hash_leaves_both_roots_unwritten(self):
        self.make_bundle()
        self.digest.write_text("0" * 64)
        with self.assertRaisesRegex(ValueError, "Transfer bundle digest"):
            self.restore()
        self.assert_unwritten()
        self.make_bundle(change_manifest=lambda declared: declared["data/monitor_training/pilot.json"].update(
            sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "Bundle file digest mismatch.*pilot.json"):
            self.restore()
        self.assert_unwritten()

    def test_corrupt_archive_with_matching_digest_leaves_both_roots_unwritten(self):
        self.bundle.write_bytes(b"not a gzip tar archive")
        self.write_digest()
        with self.assertRaises(tarfile.ReadError):
            self.restore()
        self.assert_unwritten()

    def test_members_must_match_manifest_and_be_unique(self):
        self.make_bundle(change_manifest=lambda declared: declared.pop("data/monitor_training/pilot.json"))
        with self.assertRaisesRegex(ValueError, "differ from the manifest"):
            self.restore()
        self.assert_unwritten()
        self.make_bundle(entries=[*self.files, self.files[0]])
        with self.assertRaisesRegex(ValueError, "Duplicate archive member"):
            self.restore()
        self.assert_unwritten()

    def test_rejects_unsafe_archive_members_without_writing(self):
        link = tarfile.TarInfo("ropot/redirect")
        link.type, link.linkname = tarfile.SYMTYPE, "scripts"
        traversal = tarfile.TarInfo("ropot/../outside")
        for entry in (link, traversal):
            with self.subTest(member=entry.name):
                self.make_bundle(extra_members=[entry])
                with self.assertRaisesRegex(ValueError, "Unsafe archive member"):
                    self.restore()
                self.assert_unwritten()

    def test_destination_conflicts_leave_other_files_and_data_link_unwritten(self):
        self.make_bundle()
        existing = self.data / "monitor_training" / "pilot.json"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"other run")
        with self.assertRaisesRegex(ValueError, "Existing file differs"):
            self.restore()
        self.assertEqual(existing.read_bytes(), b"other run")
        self.assertFalse(self.project.exists())

    def test_changed_source_still_requires_fresh_checkout(self):
        self.make_bundle()
        self.restore()
        first_pin = self.digest.read_text().split()[0]
        source = self.files[0]
        self.make_bundle(entries=[(source[0], b"different source", source[2]), self.files[1],
                                  ("ropot/data/new-panel.json", b"{}", 0o644)])
        with self.assertRaisesRegex(ValueError, "Existing file differs.*bootstrap_gpu_pilot.sh"):
            self.restore()
        self.assertEqual((self.project / "scripts/bootstrap_gpu_pilot.sh").read_bytes(), source[1])
        self.assertEqual([path.stem for path in (self.project / ".runpod-bundles").iterdir()], [first_pin])
        self.assertFalse((self.data / "new-panel.json").exists())

    def test_destination_symlink_is_rejected_even_when_target_is_in_data(self):
        self.make_bundle()
        alternate = self.data / "actual"
        alternate.mkdir(parents=True)
        (self.data / "monitor_training").symlink_to(alternate, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Unsafe destination directory"):
            self.restore()
        self.assertFalse(self.project.exists())
        self.assertEqual(list(alternate.iterdir()), [])

    def test_conflicting_file_and_directory_in_bundle_fail_before_writing(self):
        self.make_bundle(entries=[*self.files, ("ropot/data/monitor_training", b"file", 0o644)])
        with self.assertRaisesRegex(ValueError, "conflicting file and directory path"):
            self.restore()
        self.assert_unwritten()

    def test_io_failure_removes_partial_file_and_restore_can_retry(self):
        self.make_bundle()
        with patch.object(setup_runpod.os, "fchmod", side_effect=OSError("write failed")):
            with self.assertRaisesRegex(OSError, "write failed"):
                self.restore()
        self.assertFalse((self.project / "scripts" / "bootstrap_gpu_pilot.sh").exists())
        self.assertFalse((self.project / "data").is_symlink())
        self.restore()
        self.assertTrue((self.project / "data").is_symlink())

    def test_restore_only_uses_no_subprocess_and_normal_mode_keeps_archive_commands(self):
        self.make_bundle()
        args = ["--bundle", str(self.bundle), "--project", str(self.project), "--data", str(self.data)]
        with patch.object(setup_runpod.subprocess, "run") as command, redirect_stdout(io.StringIO()):
            setup_runpod.main([*args, "--restore-only"])
            command.assert_not_called()
            setup_runpod.main(args)
        self.assertEqual([call.args[0] for call in command.call_args_list],
                         [["mountpoint", "-q", "/workspace"],
                          ["bash", str(self.project / "scripts" / "bootstrap_gpu_pilot.sh")]])


if __name__ == "__main__":
    unittest.main()

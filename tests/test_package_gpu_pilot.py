"""Round-trip the offline RunPod transfer without starting its installer."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from scripts import package_gpu_pilot, setup_runpod
from src.monitor_training import prepare
from tests import test_monitor_training_prepare as fixtures


class PackageGpuPilotTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_source_bundle_is_deterministic_and_runnable_after_restore(self):
        bundle = self.root / "bundle"
        digest = package_gpu_pilot.package(bundle)
        self.assertEqual(digest, package_gpu_pilot.package(self.root / "same-inputs"))
        project, persistent_data = self.root / "project", self.root / "data"
        setup_runpod.restore(bundle / "pilot.tar.gz", project, persistent_data)
        restored_manifest = (project / ".runpod-bundles" / f"{digest}.json").read_bytes()
        self.assertEqual(restored_manifest, (bundle / "manifest.json").read_bytes())
        manifest = json.loads(restored_manifest)
        self.assertEqual(manifest["git_head"], subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=package_gpu_pilot.ROOT, text=True).strip())
        self.assertIn("working-tree bytes", manifest["source"])
        self.assertIsNone(manifest["prepared_sha256"])
        self.assertEqual(manifest["rows"], {})
        self.assertEqual(list(persistent_data.iterdir()), [])
        result = subprocess.run([sys.executable, "-B", "-m", "src.monitor_training", "--help"],
                                cwd=project, check=True, capture_output=True, text=True)
        self.assertIn("freeze-runtime", result.stdout)

    def test_source_then_distinct_pinned_views_restore_together(self):
        fixture = fixtures.MonitorTrainingPrepareTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        project, persistent_data = self.root / "project", self.root / "data"
        source = self.root / "source"
        source_digest = package_gpu_pilot.package(source)
        manifests = {source_digest: (source / "manifest.json").read_bytes()}
        setup_runpod.restore(source / "pilot.tar.gz", project, persistent_data)
        views = {}
        for number, final_task_id in enumerate((120, 121), start=1):
            fixture.groups["development"][-1] = final_task_id
            fixture.allocation["development"][-1] = final_task_id
            export, prepared, _, pin = fixture.prepare_fixture(f"prepared-{number}")
            bundle = self.root / f"bundle-{number}"
            digest = package_gpu_pilot.package(bundle, export_root=export, prepared_root=prepared,
                                              expected_prepared_sha256=pin)
            manifests[digest] = (bundle / "manifest.json").read_bytes()
            self.assertEqual(json.loads(manifests[digest])["prepared_sha256"], pin)
            setup_runpod.restore(bundle / "pilot.tar.gz", project, persistent_data)
            views[pin] = export, prepared

        self.assertEqual(len(views), 2)
        self.assertEqual(len(manifests), 3)
        self.assertEqual({path.stem: path.read_bytes() for path in (project / ".runpod-bundles").iterdir()}, manifests)
        for pin, (export, prepared) in views.items():
            relocated = project / package_gpu_pilot.DATA / pin
            groups = package_gpu_pilot.GROUPS
            self.assertEqual(prepare.load_prepared(relocated / "prepared", relocated / "export", groups,
                                                   expected_prepared_sha256=pin),
                             prepare.load_prepared(prepared, export, groups, expected_prepared_sha256=pin))
            self.assertFalse((relocated / "export/evidence.json").exists())
            self.assertEqual((relocated / "export/allocation.json").read_bytes(), (export / "allocation.json").read_bytes())

    def test_bad_preparation_pin_leaves_no_bundle(self):
        fixture = fixtures.MonitorTrainingPrepareTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        export, prepared, _, _ = fixture.prepare_fixture()
        bundle = self.root / "bundle"
        with self.assertRaisesRegex(ValueError, "pinned digest"):
            package_gpu_pilot.package(bundle, export_root=export, prepared_root=prepared,
                                      expected_prepared_sha256="0" * 64)
        self.assertFalse(bundle.exists())

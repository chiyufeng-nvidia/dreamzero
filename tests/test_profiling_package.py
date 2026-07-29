from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from groot.vla.profiling import profiling_root, repository_root
from groot.vla.profiling.artifact_digest import (
    build_digest_document,
    validate_digest_document,
)
from groot.vla.profiling.cli import resolve_entry


class ProfilingPackageTest(unittest.TestCase):
    def test_repository_local_entries_exist(self) -> None:
        self.assertEqual(profiling_root(), repository_root() / "profiling")
        self.assertEqual(
            resolve_entry("profile-nsys", slurm=True),
            profiling_root()
            / "kv_refill_nvfp4"
            / "slurm"
            / "profile_nsys_unified.sbatch",
        )
        for kind in (
            "semantic",
            "build-engine",
            "golden",
            "serving-sim",
            "serve",
            "analyze-nsys",
            "analyze-ncu",
            "extract-traces",
            "extract-nvfp4",
            "verify-nvfp4",
        ):
            self.assertTrue(resolve_entry(kind).is_file(), kind)

    def test_profiling_code_does_not_import_outer_study(self) -> None:
        roots = (profiling_root(), repository_root() / "groot" / "vla" / "profiling")
        offenders: list[str] = []
        for root in roots:
            for path in root.rglob("*"):
                if path.suffix not in {".py", ".sh", ".sbatch"}:
                    continue
                if "wam_study" in path.read_text(encoding="utf-8"):
                    offenders.append(str(path.relative_to(repository_root())))
        self.assertEqual(offenders, [])

    def test_digest_document_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            artifact = workspace / "inputs"
            artifact.mkdir()
            (artifact / "a.txt").write_text("alpha\n", encoding="utf-8")
            (artifact / ".cache").mkdir()
            (artifact / ".cache" / "ignored").write_text("ignored", encoding="utf-8")
            document = build_digest_document(
                workspace=workspace,
                artifact_id="fixture",
                path=artifact,
                exclude=(".cache/**",),
            )
            payload = json.loads(json.dumps(document.to_dict()))
            restored = validate_digest_document(
                payload,
                artifact_id="fixture",
                exclude=(".cache/**",),
            )
            self.assertEqual(restored.result.sha256, document.result.sha256)
            self.assertEqual([entry.path for entry in restored.result.entries], ["a.txt"])

    def test_target_contracts_are_versioned_with_source(self) -> None:
        contracts = profiling_root() / "contracts"
        for name in ("ncu-targets.json", "ncu-cache-sensitivity.json"):
            payload = json.loads((contracts / name).read_text(encoding="utf-8"))
            self.assertIsInstance(payload, dict)


if __name__ == "__main__":
    unittest.main()

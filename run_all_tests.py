"""Unified cross-platform test runner executing all Phase 4–8 verification suites."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


SUITES = [
    ("Phase 8 — AI Quality Evaluation", "tests/test_phase8.py"),
    ("Phase 7 — SQLite History & Progress", "tests/test_phase7.py"),
    ("Phase 6 — AI Quiz Generator & Scoring", "tests/test_phase6.py"),
    ("Phase 5 — Study Modes & Flashcards", "tests/test_phase5.py"),
    ("Phase 4 — RAG, Embeddings & ChromaDB", "tests/test_phase4.py"),
]


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    print(f"Running all verification suites from: {repo_root}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)
        env["STUDY_NOTES_DB_PATH"] = str(Path(tmp_dir) / "unified_test_history.db")
        env["GEMINI_API_KEY"] = ""

        failed: list[str] = []
        for label, rel_path in SUITES:
            script_path = repo_root / rel_path
            print(f"\n=== Running {label} ({rel_path}) ===")
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(repo_root),
                env=env,
                check=False,
            )
            if proc.returncode != 0:
                failed.append(label)
                print(f"FAILED: {label} (exit code {proc.returncode})")
            else:
                print(f"PASSED: {label}")

    print("\n" + "=" * 56)
    if failed:
        print(f"TEST RUN FAILED: {len(failed)} suite(s) failed -> {', '.join(failed)}")
        return 1
    print(f"ALL {len(SUITES)} SUITES PASSED SUCCESSFULLY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Run a published mHC evaluation archive in a new directory on NSSL-5090X8."""

import argparse
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

FILES = {
    "e2e": ("bench.sh", "summarize.py"),
    "logits": (
        "launch.sh", "run-original-triton.sh", "bootstrap.py", "mhc_history_replay.py",
        "fixture.json", "replay.ready", "analyze.py",
    ),
    "quality": (
        "launch.sh", "bootstrap.py", "task_eval.py", "fixture.json", "quality.ready",
        "score.py",
    ),
}
SCRIPTS = {
    "e2e": ("bench.sh",),
    "logits": ("launch.sh", "run-original-triton.sh"),
    "quality": ("launch.sh",),
}
ANALYSIS = {
    "e2e": ("summarize.py", "summary.json"),
    "logits": ("analyze.py", "analysis.json"),
    "quality": ("score.py", "quality-summary.json"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=FILES)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path, help="new working directory")
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[3]
    work = args.output.resolve()
    with ZipFile(args.archive) as archive:
        for name in FILES[args.suite]:
            archive.getinfo(name)
        work.mkdir(parents=True, exist_ok=False)
        source = work / "source"
        source.symlink_to(repo, target_is_directory=True)
        run_dir = work if args.suite == "e2e" else work / args.suite
        run_dir.mkdir(exist_ok=True)
        for name in FILES[args.suite]:
            archive.extract(name, run_dir)

    env = {**os.environ, "MINIVLLM_SEQUENCE_PARALLEL": "0"}
    for script in SCRIPTS[args.suite]:
        subprocess.run(["bash", script], cwd=run_dir, check=True, env=env)
    analysis, result = ANALYSIS[args.suite]
    with (run_dir / result).open("w") as output:
        subprocess.run([sys.executable, analysis], cwd=run_dir, check=True, stdout=output)
    print(run_dir / result)


if __name__ == "__main__":
    main()

"""Build the clean export (data/export/clean) on Kaggle, the same steps as `modal_app.py::data` + `::sobench`, without Modal.

    cd /kaggle/working/parsedDoc
    python kaggle_data.py                    # download the 3 Drive archives, clean, rebalance, audit, SO-Bench, SFT-clean
    python kaggle_data.py --no-sobench       # leave SO-Bench out (it downloads tens of GB of source images)
    python kaggle_data.py --config config/train_a100.yaml    # the config whose preset / exclude_languages are used

Every step is skipped when its result is already there, so a stopped run can be started again. Needs: pip install gdown pyyaml
(and the repo's own requirements). The result is data/export/clean, the `--root` of train.evaluation.gen_eval.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent

# the same Google Drive archives as modal_app.py: the unverified export, the labeller state and the page images
ARCHIVES = (("1ShnLBQPTcWfS767rutZtL2UOLo_Bv-Cz", "dataset_unverified.zip", "data/export"),
            ("1KK7G13uj3ot94DIWdfDPlBQkV-3yDWyo", "labeller_state.zip", "."),
            ("10zFnjq8EdTElEgeT_8-anUxSFvcYJWUU", "images.zip", "."))
SOBENCH_REPO = "data/ml-sobench"
SOBENCH_RAW = "/tmp/sobench_raw"              # scratch: what SO-Bench's download.py writes (tens of GB), not kept
SOBENCH_OWN_REPEAT = 2
MAX_DROP_SHARE = 0.10


def run(cmd: list[str], ok: tuple[int, ...] = (0,)) -> None:
    print("$", " ".join(cmd), flush=True)
    code = subprocess.run(cmd, cwd=HERE).returncode
    if code not in ok:
        raise SystemExit(f"command failed with exit code {code}: {' '.join(cmd[:4])} ...")


def config_value(config: str, key: str, default):
    import yaml

    for section in yaml.safe_load((HERE / config).read_text()).values():
        if isinstance(section, dict) and key in section:
            return section[key]
    return default


def download_archives(work: Path) -> None:
    import gdown

    marker = HERE / "data" / ".prepared"
    if marker.exists():
        print("archives already downloaded and unpacked", flush=True)
        return
    work.mkdir(parents=True, exist_ok=True)
    (HERE / "data" / "export").mkdir(parents=True, exist_ok=True)
    for file_id, name, target in ARCHIVES:
        path = work / name
        if gdown.download(id=file_id, output=str(path), quiet=False) is None:
            raise SystemExit(f"failed to download {name} (Drive may be over its download quota: try again later)")
        if not zipfile.is_zipfile(path):
            raise SystemExit(f"not a zip archive: {path} (Drive may have returned a quota page)")
        print(f"extracting {name} into {HERE / target}", flush=True)
        with zipfile.ZipFile(path) as archive:
            archive.extractall(HERE / target)
        path.unlink()                              # Kaggle's disk is small: free the archive at once
    if not (HERE / "data/export/unverified/train.jsonl").is_file():
        raise SystemExit("data/export/unverified/train.jsonl is missing after extraction: check the archive layout")
    marker.write_text("ok\n")


def sft_clean(clean: Path, config: str) -> None:
    import json

    preset = config_value(config, "preset", "structured")
    descriptions = config_value(config, "descriptions", None)
    report = clean / "clean_report.json"
    cmd = [sys.executable, "-m", "train.examples.clean", str(clean), "--splits", "train", "val", "--preset", preset,
           "--report", str(report)]
    if descriptions:
        cmd += ["--descriptions", str(descriptions)]
    run(cmd, ok=(0, 1))
    for split in json.loads(report.read_text()):
        print(f"SFT clean {split['split']}: kept {split['kept']} of {split['records']}, dropped {split['dropped']}", flush=True)
        if split["records"] and split["dropped"] / split["records"] > MAX_DROP_SHARE:
            raise SystemExit(f"SFT cleaning of {split['split']} dropped more than {MAX_DROP_SHARE:.0%}: the build is broken")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/train_a100.yaml")
    parser.add_argument("--no-sobench", action="store_true")
    parser.add_argument("--work-dir", default="/tmp/downloads", help="where the archives are put before unpacking")
    args = parser.parse_args()

    download_archives(Path(args.work_dir))
    clean = HERE / "data" / "export" / "clean"
    if not (clean / "train.jsonl").is_file():
        run([sys.executable, "-m", "labeller.clean", str(HERE / "data/export/unverified"), str(clean)])
    skipped = re.findall(r"[a-z]+", str(config_value(args.config, "exclude_languages", None) or []))
    run([sys.executable, "-m", "labeller.rebalance", str(clean), "--exclude-languages", *skipped])
    run([sys.executable, "-m", "labeller.audit", str(clean)])
    if not args.no_sobench and not (clean / ".sobench").exists():
        run([sys.executable, "-m", "corpus.sobench", "--out", str(clean), "--repo", str(HERE / SOBENCH_REPO), "--clone",
             "--raw-dir", SOBENCH_RAW, "--own-repeat", str(SOBENCH_OWN_REPEAT), "--download"])
        (clean / ".sobench").write_text("ok\n")
    elif (clean / ".sobench").exists():
        run([sys.executable, "-m", "corpus.sobench", "--out", str(clean), "--repo", str(HERE / SOBENCH_REPO), "--clone",
             "--raw-dir", SOBENCH_RAW, "--own-repeat", str(SOBENCH_OWN_REPEAT)])    # put it back from the kept images
    sft_clean(clean, args.config)
    print(f"done: {clean}", flush=True)


if __name__ == "__main__":
    main()

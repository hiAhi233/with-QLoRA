"""Collect completed low-resource arms and verified adapters without repeated chat updates."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import paramiko

from tools.ablation_transport import connect
from tools.collect_semantic_ablation import REMOTE, copy

TAG = "report_data_efficiency_20261124"
ROOT = Path("results") / TAG
ARMS = ("neither", "semantics_only", "localization_only", "both")
SIZES = (400, 200, 100, 50)


def collect(args):
    verified = set()
    deadline = time.monotonic() + 24 * 3600
    ROOT.mkdir(parents=True, exist_ok=True)
    while time.monotonic() < deadline:
        client = None
        try:
            client = connect(args)
            with client.open_sftp() as sftp:
                sftp.get_channel().settimeout(40)
                def read(path):
                    try:
                        with sftp.open(f"{REMOTE}/{path}") as stream:
                            return json.loads(stream.read())
                    except FileNotFoundError:
                        return None

                for name in ("protocol.json",):
                    copy(sftp, f"experiments/{TAG}/{name}", ROOT / name)
                progress = read(f"results/{TAG}/progress.json")
                if progress:
                    (ROOT / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
                for size in SIZES:
                    for arm in ARMS:
                        key = (size, arm)
                        if key in verified:
                            continue
                        relative = f"results/{TAG}/n{size}/{arm}"
                        checkpoint = read(f"{relative}/checkpoint.json")
                        if not checkpoint:
                            continue
                        target = ROOT / f"n{size}" / arm
                        for name in ("metrics.json", "checkpoint.json", "test_predictions.jsonl", "run.log"):
                            copy(sftp, f"{relative}/{name}", target / name)
                        for stage in ("align", "joint"):
                            for name in ("history.json", "status.json"):
                                copy(sftp, f"runs/{TAG}/n{size}/{arm}/{stage}/{name}", target / stage / name)
                        copy(sftp, checkpoint["path"], target / "joint/best.pt", checkpoint["sha256"])
                        verified.add(key)
                        print(f"Downloaded n={size} {arm} with verified adapter", flush=True)
                    if all((size, arm) in verified for arm in ARMS):
                        copy(sftp, f"results/{TAG}/n{size}/comparison.json", ROOT / f"n{size}/comparison.json")
                metrics = []
                for size, arm in sorted(verified, reverse=True):
                    data = json.loads((ROOT / f"n{size}/{arm}/metrics.json").read_text(encoding="utf-8"))
                    metrics.append({"train_cases": size, "arm": arm, **data["all"]})
                previous = Path("results/factorial_ablation_20261123/comparison.json")
                if previous.exists():
                    data = json.loads(previous.read_text(encoding="utf-8"))
                    metrics.extend({"train_cases": 702, "arm": arm, **data["arms"][arm]["all"]} for arm in ARMS)
                (ROOT / "learning_curve.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
                with (ROOT / "learning_curve.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                    fields = ("train_cases", "arm", "BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L")
                    writer = csv.writer(stream)
                    writer.writerow(fields)
                    for row in metrics:
                        writer.writerow([row["train_cases"], row["arm"],
                                         *(round(row[key] * 100, 4) for key in fields[2:])])
                try:
                    with sftp.open(f"{REMOTE}/logs/{TAG}/exit_code") as stream:
                        exit_code = int(stream.read())
                except FileNotFoundError:
                    exit_code = None
                if exit_code is not None:
                    copy(sftp, f"logs/{TAG}/driver.log", ROOT / "driver.log")
                    complete = exit_code == 0 and len(verified) == 16
                    (ROOT / "download_status.json").write_text(
                        json.dumps({"complete": complete, "cloud_exit": exit_code,
                                    "verified_arms": len(verified)}, indent=2), encoding="utf-8")
                    if complete:
                        return
                    if exit_code:
                        raise SystemExit(f"Cloud job failed. See {ROOT / 'driver.log'}")
        except (OSError, EOFError, paramiko.SSHException, ValueError) as error:
            print(f"{datetime.now().isoformat()}: {error}", flush=True)
        finally:
            if client:
                client.close()
        time.sleep(300)
    raise SystemExit("Collection timed out after 24 hours")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    collect(parser.parse_args())


"""Monitor this authorized run and download completed artifacts; no scheduling."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time

import paramiko

from tools.ablation_transport import connect


REMOTE = "/root/autodl-tmp/MedRRG_Cloud"
TAG = "localizer_ablation_20261122"
BRANCHES = ("localized_adm", "uniform_raw", "localized_raw")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, required=True)
    a = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = root / "results" / TAG
    target.mkdir(parents=True, exist_ok=True)
    previous = None
    downloaded = set()
    while True:
        client = None
        try:
            client = connect(a)
            with client.open_sftp() as sftp:
                sftp.get_channel().settimeout(20)
                def fetch(relative):
                    try:
                        with sftp.open(f"{REMOTE}/{relative}") as f:
                            return f.read().decode()
                    except FileNotFoundError:
                        return None
                stages = {}
                for branch in BRANCHES:
                    stages[branch] = {}
                    for stage in ("align", "joint"):
                        history = fetch(f"runs/{TAG}/{branch}/{stage}/history.json")
                        if history:
                            stages[branch][stage] = json.loads(history)
                    for name in ("test_metrics.json", "test_predictions.jsonl"):
                        relative = f"results/{TAG}/{branch}/{name}"
                        text = fetch(relative)
                        if text:
                            directory = target / branch
                            directory.mkdir(exist_ok=True)
                            (directory / name).write_text(text, encoding="utf-8")
                            if name == "test_predictions.jsonl":
                                stages[branch]["generated"] = len(text.splitlines())
                            else:
                                stages[branch]["metrics"] = json.loads(text)
                    # Persist training logs so monitoring evidence survives migration.
                    for stage, history in ((s, stages[branch].get(s)) for s in ("align", "joint")):
                        if history:
                            directory = target / branch / stage
                            directory.mkdir(parents=True, exist_ok=True)
                            (directory / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
                status = {"updated": datetime.now().isoformat(timespec="seconds"), "stages": stages,
                          "driver_exit": fetch(f"logs/{TAG}/exit_code")}
                (target / "monitor_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
                signature = json.dumps(stages, sort_keys=True)
                if signature != previous:
                    compact = {b: {**{s: stages[b][s][-1] for s in ("align", "joint") if s in stages[b]},
                                   **{k: stages[b][k] for k in ("generated", "metrics") if k in stages[b]}}
                               for b in BRANCHES}
                    print(json.dumps({"updated": status["updated"], "stages": compact}, ensure_ascii=False), flush=True)
                    previous = signature
                if status["driver_exit"] is not None:
                    if status["driver_exit"].strip() != "0":
                        driver = fetch(f"logs/{TAG}/driver.log") or ""
                        (target / "driver.log").write_text(driver, encoding="utf-8")
                        raise RuntimeError(f"Remote driver failed: {driver[-4000:]}")
                    for name in ("comparison.json", "report_comparisons.jsonl"):
                        text = fetch(f"results/{TAG}/{name}")
                        if not text:
                            raise RuntimeError(f"Missing final artifact {name}")
                        (target / name).write_text(text, encoding="utf-8")
                    for branch in BRANCHES:
                        destination = target / branch / "joint" / "best.pt"
                        source = f"{REMOTE}/runs/{TAG}/{branch}/joint/best.pt"
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        sftp.get(source, str(destination))
                        _, stdout, stderr = client.exec_command(f"sha256sum {source}")
                        expected = stdout.read().decode().split()[0]
                        actual = hashlib.sha256(destination.read_bytes()).hexdigest()
                        if expected != actual:
                            raise RuntimeError(f"Downloaded adapter hash mismatch: {branch}")
                        print(f"Verified final adapter {branch}: {actual}", flush=True)
                    (target / "download_complete.json").write_text(json.dumps({"complete": True}), encoding="utf-8")
                    print("All three ablation arms complete and downloaded.", flush=True)
                    return
        except (OSError, EOFError, paramiko.SSHException) as error:
            print(f"Temporary monitoring connection error: {error}", flush=True)
        finally:
            if client:
                client.close()
        time.sleep(20)


if __name__ == "__main__":
    main()

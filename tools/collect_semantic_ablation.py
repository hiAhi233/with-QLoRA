"""Download the semantic ablation outputs after the cloud job completes."""
import argparse
import hashlib
from pathlib import Path
import time

import paramiko

from report_pipeline.data import write_json
from tools.ablation_transport import connect


REMOTE = "/root/autodl-tmp/MedRRG_Cloud"
TAG = "semantic_ablation_20261122"
RESULTS = f"results/{TAG}"


def copy(sftp, source, target, digest=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".partial")
    sftp.get(f"{REMOTE}/{source}", str(temporary))
    if digest and hashlib.sha256(temporary.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch: {source}")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    target = Path(RESULTS)
    deadline = time.monotonic() + 3 * 3600
    while time.monotonic() < deadline:
        client = None
        try:
            client = connect(args)
            with client.open_sftp() as sftp:
                sftp.get_channel().settimeout(30)
                try:
                    with sftp.open(f"{REMOTE}/logs/{TAG}/evaluation.exit") as stream:
                        status = int(stream.read())
                except FileNotFoundError:
                    status = None
                if status is not None:
                    for name in ("visual_only.log", "evaluation.log"):
                        copy(sftp, f"logs/{TAG}/{name}", target / name)
                    if status:
                        write_json(target / "download_status.json", {"complete": False, "cloud_exit": status})
                        raise SystemExit(status)
                    for name in ("comparison.json", "formal_comparison.json", "report_comparisons.jsonl",
                                 "semantic_donors.json", "checkpoint.sha256",
                                 "visual_only/test_predictions.jsonl", "visual_only/test_metrics.json",
                                 "within_domain/test_predictions.jsonl", "across_domains/test_predictions.jsonl"):
                        copy(sftp, f"{RESULTS}/{name}", target / name)
                    for stage in ("align", "joint"):
                        source = f"runs/{TAG}/visual_only/{stage}/history.json"
                        copy(sftp, source, target / "visual_only" / stage / "history.json")
                    destination = target / "visual_only" / "joint" / "best.pt"
                    expected, source = (target / "checkpoint.sha256").read_text().split(maxsplit=1)
                    copy(sftp, source.strip(), destination, expected)
                    write_json(target / "download_status.json", {"complete": True, "checkpoint_sha256": expected})
                    return
        except (OSError, EOFError, paramiko.SSHException, ValueError) as error:
            print(f"Transfer check failed: {error}", flush=True)
        finally:
            if client:
                client.close()
        time.sleep(120)
    write_json(target / "download_status.json", {"complete": False, "reason": "download wait timed out"})


if __name__ == "__main__":
    main()


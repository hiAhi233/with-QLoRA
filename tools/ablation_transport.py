"""SSH transport; password is read from an environment variable, never stored."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import time
import paramiko


def connect(args):
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(args.host, port=args.port, username="root", password=os.environ["ABLATION_SSH_PASSWORD"],
                   timeout=20, banner_timeout=20, auth_timeout=20)
    return client


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", required=True)
    p.add_argument("--port", required=True, type=int)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("exec")
    s.add_argument("command")
    s = sub.add_parser("put")
    s.add_argument("source", type=Path)
    s.add_argument("target")
    s.add_argument("--workers", type=int, default=4)
    s = sub.add_parser("get")
    s.add_argument("source")
    s.add_argument("target", type=Path)
    a = p.parse_args()
    c = connect(a)
    try:
        if a.action == "exec":
            _, out, err = c.exec_command(a.command)
            for line in out:
                print(line, end="", flush=True)
            errors = err.read().decode()
            if errors:
                print(errors, flush=True)
            raise SystemExit(out.channel.recv_exit_status())
        if a.action == "get":
            a.target.parent.mkdir(parents=True, exist_ok=True)
            with c.open_sftp() as sftp:
                sftp.get(a.source, str(a.target))
            return
        size = a.source.stat().st_size
        with c.open_sftp() as sftp:
            with sftp.open(a.target + ".partial", "wb") as f:
                f.truncate(size)
        chunk = 16 * 1024**2
        started, completed = time.monotonic(), 0
        def block(offset):
            conn = connect(a)
            try:
                with paramiko.SFTPClient.from_transport(conn.get_transport(), window_size=128 * 1024**2,
                                                       max_packet_size=1024**2) as sftp, sftp.open(a.target + ".partial", "r+b") as dest, a.source.open("rb") as source:
                    source.seek(offset)
                    data = source.read(chunk)
                    dest.seek(offset)
                    dest.set_pipelined(True)
                    dest.write(data)
                    return len(data)
            finally:
                conn.close()
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for task in as_completed([pool.submit(block, offset) for offset in range(0, size, chunk)]):
                completed += task.result()
                elapsed = time.monotonic() - started
                print(f"{a.source.name} {completed / size:.0%} {completed / 1024**2 / elapsed:.1f} MiB/s", flush=True)
        with c.open_sftp() as sftp:
            sftp.posix_rename(a.target + ".partial", a.target)
    finally:
        c.close()


if __name__ == "__main__":
    main()

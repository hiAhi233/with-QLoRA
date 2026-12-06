"""Select an independent ten-case non-tumor pilot and pack its exact inputs."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments/localizer_three_runs_20261120"
DOMAINS = {
    "isles": ("ISLES22", "ischemic stroke", ("DWI", "ADC"), "run_1_isles"),
    "wmh": ("WMH", "white matter hyperintensity", ("FLAIR", "T1"), "run_2_wmh"),
}


def jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def add_file(archive, source, relative):
    archive.add(source.resolve(strict=True), arcname=f"MedRRG_Cloud/{relative}", recursive=False)


def prepare(source, output):
    texts = {row["case_id"]: row for row in jsonl(ROOT / "data/report_text_5domain/cases.jsonl")}
    output.mkdir(parents=True, exist_ok=True)
    archive_path = output / "domain_pilot.tar"
    rows = []
    with tarfile.open(archive_path, "x") as archive:
        for domain, (folder, text_domain, modalities, run) in DOMAINS.items():
            slices = jsonl(EXPERIMENTS / f"data_{domain}/dataset.jsonl")
            used = {row["case_id"].split(":", 1)[-1] for row in slices if row["split"] in {"train", "val"}}
            pool = []
            for item in jsonl(source / folder / "case_index.jsonl"):
                cid = item["case_id"]
                ref = texts.get(cid)
                if not ref or ref["domain"] != text_domain or ref["split"] not in {"val", "test"} or cid in used:
                    continue
                mask = nib.load(source / item["mask"])
                pixels = np.asanyarray(mask.dataobj)
                foreground = pixels == 1 if domain == "wmh" else pixels > 0
                if foreground.any():
                    volume = float(foreground.sum() * np.prod(mask.header.get_zooms()[:3]))
                    pool.append((ref["split"], volume, cid, item))
            preferred = [item for item in pool if item[0] == "val"]
            chosen_pool = preferred if len(preferred) >= 5 else [item for item in pool if item[0] == "test"]
            if len(chosen_pool) < 5:
                raise ValueError(f"Fewer than five disjoint, annotated {domain} cases")
            chosen_pool.sort(key=lambda item: (item[1], item[2]))
            ranks = np.linspace(0, len(chosen_pool) - 1, 5).round().astype(int)
            for i in ranks:
                split, volume, cid, item = chosen_pool[i]
                base = f"data/domain_pilot/{domain}/{cid}"
                volumes = {}
                for modality in modalities:
                    relative = f"{base}/{modality}.nii.gz"
                    add_file(archive, source / item["images"][modality], relative)
                    volumes[modality] = relative
                mask = f"{base}/mask.nii.gz"
                add_file(archive, source / item["mask"], mask)
                rows.append({"case_id": cid, "domain": domain, "original_report_split": split,
                             "volumes": volumes, "mask": mask, "target_volume_mm3": volume,
                             "reference": texts[cid]["report"]})
            add_file(archive, EXPERIMENTS / run / "checkpoint_selected.pt",
                     f"weights/domain_pilot/{domain}.pt")
            print(f"{domain}: {len(chosen_pool)} eligible {chosen_pool[0][0]} cases, selected "
                  + ", ".join(chosen_pool[i][2] for i in ranks), flush=True)
        add_file(archive, ROOT / "results/cloud_4090_20261120/mri_joint/best.pt",
                 "weights/domain_pilot/decoder_adapter.pt")
        payload = ("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)).encode()
        info = tarfile.TarInfo("MedRRG_Cloud/data/domain_pilot/cases.jsonl")
        info.size = len(payload)
        archive.addfile(info, io.BytesIO(payload))
    digest = sha256()
    with archive_path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    (output / "PILOT_SHA256.txt").write_text(f"{digest.hexdigest()}  {archive_path.name}\n", encoding="ascii")
    print(f"{archive_path} ({archive_path.stat().st_size / 1024**2:.1f} MiB)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    prepare(options.source, options.output)

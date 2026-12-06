from pathlib import Path
from collections import Counter
import hashlib,json,shutil,zipfile
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
out=ROOT/"experiments/brain_ad_baselines_20261128"
out.mkdir(parents=True,exist_ok=True)
bundle=out/"bundle"
bundle.mkdir(exist_ok=True)
sources={
 "aaclip":Path(r"D:\图神经网络\小样本原型学习\AA-CLIP"),
 "madclip":Path(r"D:\图神经网络\小样本原型学习\MadCLIP\MadCLIP"),
}
for method,source in sources.items():
 for folder in ("brain","model","CLIP","Prompt","dataset"):
  if not (source/folder).exists():continue
  for p in (source/folder).rglob("*"):
   if p.is_file() and p.suffix in (".py",".json",".gz",".txt") and "__pycache__" not in p.parts:
    target=bundle/method/p.relative_to(source)
    target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
 for p in source.glob("*.py"):
  target=bundle/method/p.name;shutil.copy2(p,target)
 shutil.copy2(source/"LICENSE",bundle/method/"LICENSE")
shutil.copytree(ROOT/"lesion_detector",bundle/"lesion_detector",dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
manifests={
 "triple":Path(r"D:\图神经网络\医学文本报告生成\融合尝试Transformer版\MedADM_RRG\experiments\men_and_triple_k32_20261118\data_triple\dataset.jsonl"),
 "joint5":ROOT/"experiments/localizer_three_runs_20261120/data_joint5/dataset.jsonl",
}
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
audit={}
for name,source in manifests.items():
 rows=[json.loads(l) for l in source.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
 folder=bundle/"data"/name;folder.mkdir(parents=True,exist_ok=True)
 png=folder/"png";png.mkdir(exist_ok=True)
 groups={k:[] for k in ("train","val","test")}
 raw=[]
 for i,r in enumerate(rows):
  src=source.parent/r["sample"]
  target=folder/"slices"/f"{i:04d}.npz";target.parent.mkdir(exist_ok=True)
  shutil.copy2(src,target)
  with np.load(src) as f:
   im=f["image"];mask=f["mask224"]
   assert im.dtype==np.uint8 and im.shape==(224,224)
   assert bool(mask.any())==bool(r["label"])
  image=png/f"{i:04d}.png";Image.fromarray(im).save(image)
  gt=png/f"{i:04d}_mask.png"
  if r["label"]:Image.fromarray(mask.astype(np.uint8)*255).save(gt)
  row=dict(patient_id=r["case_id"],image=image.relative_to(folder).as_posix(),
           mask=gt.relative_to(folder).as_posix() if r["label"] else None,
           label=r["label"],image_sha256=digest(image),
           mask_sha256=digest(gt) if r["label"] else None,
           domain=r["domain"],id=r["id"])
  row["class"]="abnormal" if r["label"] else "normal"
  groups[r["split"]].append(row)
  raw.append({**r,"sample":target.relative_to(folder).as_posix()})
 for a,b in (("train","val"),("train","test"),("val","test")):
  assert not {r["patient_id"] for r in groups[a]} & {r["patient_id"] for r in groups[b]}
 assert Counter(r["label"] for r in groups["train"])=={0:16,1:16}
 assert len({r["patient_id"] for r in groups["train"]})==32
 mf=folder/"manifests";mf.mkdir(exist_ok=True)
 for stem,split in (("train_candidate_pool","train"),("source_val","val"),("source_test_disjoint","test"),("support_k32_seed0","train")):
  m=dict(name=stem,split=split,patient_id_rule="explicit_case_id",items=groups[split])
  if stem.startswith("support"):m.update(k=32,seed=0)
  (mf/f"{stem}.json").write_text(json.dumps(m,indent=2),encoding="utf8")
 (folder/"dataset.jsonl").write_text("".join(json.dumps(r)+"\n" for r in raw),encoding="utf8")
 audit[name]={"source_manifest_sha256":digest(source),"counts":{k:len(v) for k,v in groups.items()},"support_domains":dict(Counter(r["domain"] for r in groups["train"]))}
(bundle/"protocol.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
with zipfile.ZipFile(out/"code_data.zip","w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in bundle.rglob("*"):
  if p.is_file():z.write(p,p.relative_to(bundle))
print(json.dumps(audit));print("MiB",(out/"code_data.zip").stat().st_size/1024**2)


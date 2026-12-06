"""Export the existing NPC K32 split for AA-CLIP and MadCLIP."""
from pathlib import Path
from collections import Counter
import hashlib,json,shutil,zipfile
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/npc_ad_baselines_20261128"
bundle=OUT/"bundle";bundle.mkdir(parents=True,exist_ok=True)
previous=ROOT/"experiments/brain_ad_baselines_20261128/bundle"
for method in ("aaclip","madclip","lesion_detector"):
 shutil.copytree(previous/method,bundle/method,dirs_exist_ok=True,ignore=shutil.ignore_patterns("__pycache__"))
p=bundle/"aaclip/brain/engine.py"
s=p.read_text(encoding="utf-8");old="    if obj in ('Kidney', 'Liver'):"
assert old in s
s=s.replace(old,"    if obj == 'Nasopharynx':\n        return get_adapted_single_class_text_embedding(model, 'Nasopharynx', obj, next(model.parameters()).device)\n"+old)
p.write_text(s,encoding="utf-8")
p=bundle/"aaclip/dataset/constants.py"
p.write_text(p.read_text(encoding="utf-8")+"\nCLASS_NAMES['Nasopharynx'] = ['Nasopharynx']\nREAL_NAMES['Nasopharynx'] = {'Nasopharynx': 'nasopharynx'}\n",encoding="utf-8")
p=bundle/"madclip/brain/engine.py"
s=p.read_text(encoding="utf-8")
s=s.replace("if config['obj'] not in ('Brain', 'Kidney', 'Liver'):","if config['obj'] not in ('Brain', 'Kidney', 'Liver', 'Nasopharynx'):")
s=s.replace("obj must be Brain, Kidney, or Liver","obj must be Brain, Kidney, Liver, or Nasopharynx")
p.write_text(s,encoding="utf-8")
p=bundle/"madclip/Prompt/promptChooser.py"
s=p.read_text(encoding="utf-8");pos=s.index("class PromptChooser")
p.write_text(s[:pos]+"REAL_NAME['Nasopharynx'] = 'nasopharynx'\n\n"+s[pos:],encoding="utf-8")
source=Path(r"D:\图神经网络\医学文本报告生成\融合尝试Transformer版\MedADM_RRG\experiments\npc_and_four_k32_20261119\data_npc\dataset.jsonl")
rows=[json.loads(l) for l in source.read_text(encoding="utf-8-sig").splitlines() if l.strip()]
folder=bundle/"data/npc";folder.mkdir(parents=True,exist_ok=True)
png=folder/"png";png.mkdir(exist_ok=True)
groups={k:[] for k in ("train","val","test")};raw=[]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
for i,r in enumerate(rows):
 target=folder/"slices"/f"{i:04d}.npz";target.parent.mkdir(exist_ok=True)
 shutil.copy2(source.parent/r["sample"],target)
 with np.load(target) as f:im=f["image"];mask=f["mask224"]
 assert im.shape==(224,224) and im.dtype==np.uint8 and bool(mask.any())==bool(r["label"])
 image=png/f"{i:04d}.png";Image.fromarray(im).save(image)
 gt=png/f"{i:04d}_mask.png"
 if r["label"]:Image.fromarray(mask.astype(np.uint8)*255).save(gt)
 row=dict(patient_id=r["case_id"],image=image.relative_to(folder).as_posix(),mask=gt.relative_to(folder).as_posix() if r["label"] else None,
          label=r["label"],image_sha256=digest(image),mask_sha256=digest(gt) if r["label"] else None,domain=r["domain"],id=r["id"])
 row["class"]="abnormal" if r["label"] else "normal"
 groups[r["split"]].append(row);raw.append({**r,"sample":target.relative_to(folder).as_posix()})
for a,b in (("train","val"),("train","test"),("val","test")):
 assert not {r["patient_id"] for r in groups[a]} & {r["patient_id"] for r in groups[b]}
 assert not {r["image_sha256"] for r in groups[a]} & {r["image_sha256"] for r in groups[b]}
assert Counter(r["label"] for r in groups["train"])=={0:16,1:16}
assert len({r["patient_id"] for r in groups["train"]})==32
mf=folder/"manifests";mf.mkdir(exist_ok=True)
for stem,split in (("train_candidate_pool","train"),("source_val","val"),("source_test_disjoint","test"),("support_k32_seed0","train")):
 m=dict(name=stem,split=split,patient_id_rule="explicit_case_id",items=groups[split])
 if stem.startswith("support"):m.update(k=32,seed=0)
 (mf/f"{stem}.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
(folder/"dataset.jsonl").write_text("".join(json.dumps(r)+"\n" for r in raw),encoding="utf-8")
audit={"source_manifest_sha256":digest(source),"counts":{s:dict(Counter(r["label"] for r in rs)) for s,rs in groups.items()},
       "patient_disjoint":True,"hash_disjoint":True,"seed":0,"modality":"axial T2 MRI from prior NPC protocol",
       "prompts":"Same anomaly templates with organ name changed to nasopharynx.",
       "normal_definition":"Original label-zero support includes normal controls; validation/test use the original lesion-free slices.",
       "train_epochs":{"aaclip":[5,20],"madclip":60},"evaluation_grid":224}
(bundle/"protocol.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")
for method in ("aaclip","madclip"):(bundle/f"{method}_npc.json").write_text(json.dumps({"obj":"Nasopharynx"}))
ev=(previous/"shared_evaluate.py").read_text()
assert 'choices=("triple","joint5")' in ev
(bundle/"shared_evaluate.py").write_text(ev.replace('choices=("triple","joint5")','choices=("npc",)'),encoding="utf-8")
driver=(previous/"run_all.sh").read_text().replace("for setting in triple joint5; do","for setting in npc; do")
driver=driver.replace("--k 32 --seed 0 --weight ../clip.pt","--k 32 --seed 0 --weight ../clip.pt --config ../"+"$"+"{method}_npc.json")
(bundle/"run_all.sh").write_text(driver,encoding="utf-8")
with zipfile.ZipFile(OUT/"npc_code_data.zip","w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in bundle.rglob("*"):
  if p.is_file():z.write(p,p.relative_to(bundle))
print(json.dumps(audit));print("MiB",(OUT/"npc_code_data.zip").stat().st_size/1024**2)


"""Collect four baseline runs and compare with the archived original detector."""
import json,time,hashlib
from pathlib import Path
from types import SimpleNamespace
import paramiko
from tools.ablation_transport import connect

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/brain_ad_baselines_20261128"
REMOTE="/root/autodl-tmp/BrainBaselines"
OUT.mkdir(parents=True,exist_ok=True)
args=SimpleNamespace(host="connect.bjb1.seetacloud.com",port=27498)
downloaded=set()
def fetch(sftp,relative,target):
 target.parent.mkdir(parents=True,exist_ok=True)
 tmp=target.with_suffix(target.suffix+".partial")
 sftp.get(REMOTE+"/"+relative,str(tmp));tmp.replace(target)

def comparison():
 result={}
 sources={
  "triple":Path(r"D:\图神经网络\医学文本报告生成\融合尝试Transformer版\MedADM_RRG\experiments\men_and_triple_k32_20261118\run_triple\test_all\metrics.json"),
  "joint5":ROOT/"experiments/localizer_three_runs_20261120/eval_3_joint5/metrics.json",
 }
 for setting,source in sources.items():
  result[setting]={"ours_archived":json.loads(source.read_text(encoding="utf-8"))}
  for method in ("aaclip","madclip"):
   path=OUT/method/setting/"metrics.json"
   if path.exists():result[setting][method]=json.loads(path.read_text())
 (OUT/"comparison.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

deadline=time.monotonic()+24*3600
while time.monotonic()<deadline:
 c=None
 try:
  c=connect(args)
  with c.open_sftp() as ftp:
   ftp.get_channel().settimeout(40)
   for log in ("progress.json","driver.log","environment.txt","exit_code"):
    try:fetch(ftp,"logs/"+log,OUT/log)
    except FileNotFoundError:pass
   for method in ("aaclip","madclip"):
    for setting in ("triple","joint5"):
     key=(method,setting)
     if key in downloaded:continue
     folder=f"results/{method}/{setting}"
     try:ftp.stat(REMOTE+"/"+folder+"/metrics.json")
     except FileNotFoundError:continue
     target=OUT/method/setting
     for name in ("metrics.json","val_maps.npz","test_maps.npz"):
      fetch(ftp,folder+"/"+name,target/name)
     run=f"runs/{method}/{setting}"
     ckpt="image_best.pth" if method=="aaclip" else "checkpoints/best.pth"
     fetch(ftp,run+"/"+ckpt,target/"best.pth")
     _,o,e=c.exec_command(f"sha256sum {REMOTE}/{run}/{ckpt}",timeout=20)
     expected=o.read().decode().split()[0]
     assert hashlib.sha256((target/"best.pth").read_bytes()).hexdigest()==expected
     for name in ("train.log","evaluate.log","config.json","provenance.json","train_history.csv","history.csv","history.json"):
      try:fetch(ftp,run+"/"+name,target/name)
      except FileNotFoundError:pass
     (target/"checkpoint_sha256.txt").write_text(expected)
     downloaded.add(key);print("Downloaded and verified",key,flush=True)
   comparison()
   if (OUT/"exit_code").exists():
    status=int((OUT/"exit_code").read_text())
    (OUT/"download_status.json").write_text(json.dumps({"complete":status==0 and len(downloaded)==4,"exit":status,"downloaded":len(downloaded)}))
    if status:
     progress=json.loads((OUT/"progress.json").read_text()) if (OUT/"progress.json").exists() else {}
     if "method" in progress:
      for name in ("train.log","evaluate.log"):
       try:fetch(ftp,f"runs/{progress['method']}/{progress['setting']}/{name}",OUT/name)
       except FileNotFoundError:pass
     raise SystemExit("Remote failure; inspect downloaded logs")
    if len(downloaded)==4:break
 except (OSError,EOFError,paramiko.SSHException,AssertionError) as exc:
  print(type(exc).__name__,str(exc),flush=True)
 finally:
  if c:c.close()
 time.sleep(120)
else:raise SystemExit("Collection timed out")


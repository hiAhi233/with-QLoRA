"""Render fixed test examples with identical images and validation-locked masks."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/npc_ad_baselines_20261128/examples"
OUT.mkdir(parents=True,exist_ok=True)
data=ROOT/"experiments/npc_ad_baselines_20261128/bundle/data/npc"
rows=[json.loads(l) for l in (data/"dataset.jsonl").read_text().splitlines() if json.loads(l)["split"]=="test"]
old=Path(r"D:\图神经网络\医学文本报告生成\融合尝试Transformer版\MedADM_RRG\experiments\npc_and_four_k32_20261119\run_npc\test_all")
index=json.loads((old/"maps_index.json").read_text())
assert [r["id"] for r in rows]==[r["id"] for r in index]
images=[];masks=[];own=[]
for row,entry in zip(rows,index):
 with np.load(data/row["sample"]) as f:
  images.append(f["image"]);masks.append(f["mask224"].astype(bool))
 with np.load(old/entry["file"]) as f:
  assert np.array_equal(f["gt"],masks[-1])
  own.append(f["score"])
scores={"Ours":np.stack(own)}
thresholds={"Ours":json.loads((old/"metrics.json").read_text())["with_foreground"]["full"]["threshold"]}
for method,label in (("aaclip","AA-CLIP"),("madclip","MadCLIP")):
 folder=ROOT/"results/npc_ad_baselines_20261128"/method/"npc"
 with np.load(folder/"test_maps.npz") as f:scores[label]=f["scores"]
 thresholds[label]=json.loads((folder/"metrics.json").read_text())["threshold"]
predictions={name:score>=thresholds[name] for name,score in scores.items()}
positive=sorted((int(mask.sum()),i) for i,mask in enumerate(masks) if mask.any())
chosen=[];patients=set()
for q in (.25,.5,.75):
 rank=round(q*(len(positive)-1))
 candidates=sorted(range(len(positive)),key=lambda j:abs(j-rank))
 i=next(positive[j][1] for j in candidates if rows[positive[j][1]]["case_id"] not in patients)
 chosen.append((f"异常切片，病灶面积约第 {q*100:.0f} 百分位",i))
 patients.add(rows[i]["case_id"])
negative=[i for i,mask in enumerate(masks) if not mask.any()]
negative.sort(key=lambda i:sum(pred[i].sum() for pred in predictions.values()))
chosen.append(("无病灶切片，三方法合计误报面积居中",negative[len(negative)//2]))
plt.rcParams.update({"font.family":"SimSun","axes.unicode_minus":False})
def render_axes(axes,i):
 image=images[i];gt=masks[i]
 for ax in axes:
  ax.imshow(image,cmap="gray",vmin=0,vmax=255)
  ax.axis("off")
 axes[0].set_title("原图",fontsize=15)
 overlay=np.zeros((*gt.shape,4));overlay[gt]=[0,0.9,1,.65]
 axes[1].imshow(overlay)
 axes[1].set_title("真实病灶标注",fontsize=15)
 for ax,(name,pred) in zip(axes[2:],predictions.items()):
  mask=pred[i]
  color=np.zeros((*mask.shape,4));color[mask]=[1,.35,0,.55]
  ax.imshow(color)
  if gt.any():ax.contour(gt.astype(float),levels=[.5],colors=["cyan"],linewidths=.8)
  if gt.any():
   dice=2*(mask&gt).sum()/max(mask.sum()+gt.sum(),1)
   note=f"Dice = {100*dice:.1f}%"
  else:note=f"误报面积 = {100*mask.mean():.3f}%"
  ax.set_title(name+"\n"+note,fontsize=14)
records=[]
for number,(description,i) in enumerate(chosen,1):
 fig,axes=plt.subplots(1,5,figsize=(15,4.2))
 render_axes(axes,i)
 fig.suptitle(f"{rows[i]['id']}  |  {description}",fontsize=16,y=.98)
 fig.legend(handles=[Patch(facecolor="orangered",alpha=.6,label="模型按验证集阈值预测的病灶区域"),
                     Line2D([0],[0],color="cyan",label="真实病灶边界")],
            loc="lower center",ncol=2,frameon=False,fontsize=12)
 fig.subplots_adjust(left=.01,right=.99,top=.76,bottom=.16,wspace=.05)
 path=OUT/f"NPC_对比_{number}.png"
 fig.savefig(path,dpi=170,facecolor="white")
 plt.close(fig)
 records.append({"case":rows[i],"selection":description,"figure":path.name,"thresholds":thresholds})
(OUT/"selection.json").write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps([{"id":r["case"]["id"],"selection":r["selection"]} for r in records],ensure_ascii=False))


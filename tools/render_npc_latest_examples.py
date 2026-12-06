"""Update the previous fixed NPC examples using the fresh joint-target rerun."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'experiments/npc_ad_baselines_20261128/bundle/data/npc'
OWN = ROOT/'experiments/npc_screenshot_reproduction_20261129/original_joint_target/run_npc/test_all'
OUT = ROOT/'results/npc_ad_baselines_20261128/examples_latest_20261130'

def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))

def main():
    rows = [json.loads(l) for l in (DATA/'dataset.jsonl').read_text().splitlines() if json.loads(l)['split']=='test']
    index = read(OWN/'maps_index.json')
    assert len(rows)==len(index)==189
    assert [r['id'] for r in rows]==[r['id'] for r in index]
    images,gt,own = [],[],[]
    for row,entry in zip(rows,index):
        with np.load(DATA/row['sample']) as f:
            images.append(f['image']);gt.append(f['mask224'].astype(bool))
        with np.load(OWN/entry['file']) as f:
            assert np.array_equal(f['gt'],gt[-1]),row['id']
            own.append(f['score'])
    scores={'Ours':np.stack(own)}
    thresholds={'Ours':read(OWN/'metrics.json')['with_foreground']['full']['threshold']}
    for method,label in [('aaclip','AA-CLIP'),('madclip','MadCLIP')]:
        folder=ROOT/'results/npc_ad_baselines_20261128'/method/'npc'
        with np.load(folder/'test_maps.npz') as f:
            scores[label]=f['scores']
            # Saved evaluation exports include IDs in current baseline bundles.
            for key in ('ids','sample_ids'):
                if key in f: assert list(f[key].astype(str))==[r['id'] for r in rows]
        assert scores[label].shape==(189,224,224)
        thresholds[label]=read(folder/'metrics.json')['threshold']
    predictions={k:s>=thresholds[k] for k,s in scores.items()}
    previous=read(ROOT/'results/npc_ad_baselines_20261128/examples/selection.json')
    lookup={r['id']:i for i,r in enumerate(rows)}
    selections=[{**r, 'output_name':f'NPC_最新对比_{n}.png'} for n,r in enumerate(previous,1)]
    high_groups={}
    for name,pred in predictions.items():
        candidates=[]
        for i,mask in enumerate(gt):
            if mask.any():
                dice=float(2*(pred[i]&mask).sum()/max(pred[i].sum()+mask.sum(),1))
                candidates.append((dice,i))
        patients=set();group=[]
        for dice,i in sorted(candidates,key=lambda item:(-item[0],rows[item[1]]['id'])):
            if rows[i]['case_id'] in patients:continue
            patients.add(rows[i]['case_id'])
            filename=f'NPC_{name}_高Dice_{len(group)+1}.png'
            selections.append({'case':rows[i],'selection':f'{name} 高Dice示例 {len(group)+1}（按分数排序、不同患者）',
                               'output_name':filename,'selected_for':name})
            group.append(filename)
            if len(group)==3:break
        high_groups[name]=group
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'SimSun','axes.unicode_minus':False})
    records=[]
    for selection in selections:
        i=lookup[selection['case']['id']];image=images[i];mask=gt[i]
        fig,axes=plt.subplots(1,5,figsize=(15,4.2))
        for ax in axes:
            ax.imshow(image,cmap='gray',vmin=0,vmax=255);ax.axis('off')
        axes[0].set_title('原图',fontsize=15)
        overlay=np.zeros((*mask.shape,4));overlay[mask]=[0,.9,1,.65]
        axes[1].imshow(overlay);axes[1].set_title('真实病灶标注',fontsize=15)
        stats={}
        for ax,(name,pred) in zip(axes[2:],predictions.items()):
            m=pred[i];color=np.zeros((*m.shape,4));color[m]=[1,.35,0,.55];ax.imshow(color)
            if mask.any():
                ax.contour(mask.astype(float),levels=[.5],colors=['cyan'],linewidths=.8)
                dice=float(2*(m&mask).sum()/max(m.sum()+mask.sum(),1))
                note=f'Dice = {100*dice:.1f}%';stats[name]={'dice':dice}
            else:
                fp=float(m.mean());note=f'误报面积 = {100*fp:.3f}%';stats[name]={'false_positive_image_fraction':fp}
            ax.set_title(name+'\n'+note,fontsize=14)
        description=selection['selection'] if mask.any() else '无病灶切片（沿用上次固定病例）'
        fig.suptitle(f"{rows[i]['id']}  |  {description}\n鼻咽癌轴位T2 MRI；原发灶＋淋巴结任务；189张共同测试切片",fontsize=14,y=.99)
        fig.legend(handles=[Patch(facecolor='orangered',alpha=.6,label='按各自验证集固定阈值预测的病灶区域'),Line2D([0],[0],color='cyan',label='真实病灶边界')],loc='lower center',ncol=2,frameon=False,fontsize=12)
        fig.subplots_adjust(left=.01,right=.99,top=.72,bottom=.16,wspace=.05)
        path=OUT/selection['output_name']
        fig.savefig(path,dpi=170,facecolor='white');plt.close(fig)
        records.append({'id':rows[i]['id'],'selection':selection['selection'],
                        'selected_for':selection.get('selected_for'),'stats':stats,'figure':path.name})
    for name,files in high_groups.items():
        fig,axes=plt.subplots(3,1,figsize=(15,12.6))
        for ax,filename in zip(axes,files):
            ax.imshow(plt.imread(OUT/filename));ax.axis('off')
        fig.subplots_adjust(left=0,right=1,top=1,bottom=0,hspace=.015)
        fig.savefig(OUT/f'NPC_{name}_高Dice合集.png',dpi=170,facecolor='white');plt.close(fig)
    provenance={'scope':'Same 189-slice original joint primary+node target task. Ours uses fresh 20261129 original_joint_target checkpoint; AA-CLIP and MadCLIP use the completed 20261128 baselines, not retrained. Do not equate with the 122-slice primary-only table.',
                'thresholds':thresholds,'high_dice_selection':'Per-method descending test-slice Dice, top three distinct patients. Qualitative high-score examples, not representative averages. No threshold changes.',
                'ours_checkpoint_sha256':hashlib.sha256((OWN.parent/'checkpoint_selected.pt').read_bytes()).hexdigest(),'examples':records}
    (OUT/'selection.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(records,ensure_ascii=False))

if __name__=='__main__':main()

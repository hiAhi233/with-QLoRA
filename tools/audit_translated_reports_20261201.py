"""Read-only bilingual corpus audit; flags are review candidates, not diagnoses."""
import csv,json,re,hashlib
from collections import Counter,defaultdict
from pathlib import Path
import openpyxl
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/translated_report_audit_20261201'
TH=Path(r'D:\图神经网络\小样本原型学习\数据集\胸腺瘤CT\原始体积及ROI')
NPC=Path(r'E:\暂存\鼻咽癌')
FILES={'thymoma':TH/'胸腺瘤CT报告233例_英文中英对照_GPT.xlsx','npc':NPC/'英文报告805例/鼻咽癌805例_英文中英对照_GPT.xlsx'}
def norm(s):return re.sub(r'\s+','',str(s or '')).lower()
def text(s):return str(s or '').strip()
def numbers(s):return re.findall(r'\d+(?:\.\d+)?',str(s))

def main():
 OUT.mkdir(parents=True,exist_ok=True)
 tok=Tokenizer.from_file(r'E:\暂存\模型权重\BioMistral-7B\tokenizer.json')
 result={};allissues=[];allrows=[]
 for domain,path in FILES.items():
  w=openpyxl.load_workbook(path,read_only=True,data_only=True)
  en=list(w['English reports'].values)[1:];zh=list(w['Chinese source'].values)[1:]
  assert len(en)==len(zh)
  origpath=next(TH.glob('*别外传*.xlsx')) if domain=='thymoma' else NPC/'1320例(1).xlsx'
  orig=list(openpyxl.load_workbook(origpath,read_only=True,data_only=True).worksheets[0].values);headers=list(orig[0])
  origf=headers.index('影像所见');origi=headers.index('报告结论');origid=headers.index('自编号' if domain=='thymoma' else '影像号')
  original={str(r[origid]):r for r in orig[1:] if r[origid] is not None}
  niftis=list(TH.rglob('*-origin.nii.gz')) if domain=='thymoma' else list((NPC/'本院鼻咽癌nii最终版1000+病例谢辉整理2024-01-12').glob('*/*/*image.nii.gz'))
  byid=defaultdict(list)
  for f in niftis:
   cid=str(int(f.name[:3])) if domain=='thymoma' else f.parent.name
   byid[cid].append(str(f))
  counts=Counter();lengths=[];duplicates=defaultdict(list);details=[]
  for rownum,(e,c) in enumerate(zip(en,zh),2):
   cid=text(e[0]);assert cid==text(c[0]);f,i,n=map(text,e[1:4]);cf,ci=map(text,c[1:3]);flags=[]
   def flag(kind,detail):
    counts[kind]+=1;flags.append(kind);allissues.append([domain,cid,rownum,kind,detail])
   if not f or not i:flag('missing_section','Findings or Impression empty')
   if n:flag('source_review_note',n)
   for section,a,b in [('Findings',cf,f),('Impression',ci,i)]:
    if numbers(a)!=numbers(b):flag('numeric_sequence_difference',section+': '+str(numbers(a))+' -> '+str(numbers(b)))
    if re.search(r'[\u4e00-\u9fff]',b):flag('Chinese_in_English',section)
    if re.search(r'\bmmm\b',b):flag('malformed_unit',section+': mmm')
    if re.search(r'\d\s*m\b',b):flag('suspect_meter_unit',section+': '+str(re.findall(r'\d+(?:\.\d+)?\s*m\b',b)))
    if re.search(r'\b(?:clause|as an ai|translation)\b',b,re.I):flag('editorial_text',section)
   origrow=original.get(cid)
   if origrow is None or norm(origrow[origf])!=norm(cf) or norm(origrow[origi])!=norm(ci):flag('source_mismatch','Chinese source differs from original report selected by ID')
   if not byid[cid]:flag('no_image_id_match','No image volume found in expected source')
   if domain=='npc':
    grouped=defaultdict(set)
    for candidate in byid[cid]:
     match=re.search(r'(t1c|t1|t2)',Path(candidate).name.lower())
     if match:grouped[str(Path(candidate).parent)].add(match.group(1))
    if not any({'t1','t1c','t2'}<=s for s in grouped.values()):flag('missing_MRI_sequence','No single case export with T1/T1C/T2')
   if domain=='thymoma' and re.search('颅脑|脑室|脑干|脑回|小脑',cf):flag('brain_content_in_chest_report','Confirm scan coverage or restrict target to chest')
   report='Findings: '+f+'\nImpression: '+i
   length=len(tok.encode(report,add_special_tokens=False).ids)+1;lengths.append(length)
   start=len(tok.encode('Findings: '+f+'\nImpression:',add_special_tokens=False).ids)
   if length>384:flag('exceeds_training_384_tokens',str(length))
   if start>=383:flag('impression_lost_at_384_tokens',str(start))
   if length>256:counts['exceeds_generation_256_tokens']+=1
   duplicates[norm(report)].append(cid)
   details.append({'id':cid,'row':rownum,'tokens':length,'flags':flags,'image_candidates':byid[cid]})
   allrows.append({'domain':domain,'id':cid,'row':rownum,'zh_findings':cf,'en_findings':f,'zh_impression':ci,'en_impression':i,'notes':n})
  ordered=sorted(lengths)
  result[domain]={'file':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'rows':len(en),'unique_ids':len({text(e[0]) for e in en}),
    'counts':dict(counts),'exact_English_report_duplicates':[v for v in duplicates.values() if len(v)>1],
    'tokens':{'min':min(lengths),'median':ordered[len(ordered)//2],'p95':ordered[int(.95*(len(ordered)-1))],'max':max(lengths),'over1024':sum(x>1024 for x in lengths)},'cases':details}
  print(domain,json.dumps({k:v for k,v in result[domain].items() if k not in ['cases','file','sha256']},ensure_ascii=False))
 with (OUT/'review_issues.csv').open('w',encoding='utf-8-sig',newline='') as f:
  writer=csv.writer(f);writer.writerow(['dataset','case_id','Excel_row','issue','detail']);writer.writerows(allissues)
 (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
 (OUT/'bilingual_review.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in allrows),encoding='utf-8')

if __name__=='__main__':main()

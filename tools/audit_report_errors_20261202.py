"""Reference-text error screening; not a clinician-adjudicated clinical metric."""
import csv,json,re
from pathlib import Path
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/report_error_audit_20261202'
MODELS={'original_epoch3':'results/localizer_ablation_20261122/localized_adm/test_predictions.jsonl',
        'validation_best_epoch6':'results/report_length_15epoch_20261130/full/validation_best/test_predictions.jsonl',
        'epoch15':'results/report_length_15epoch_20261130/full/epoch15/test_predictions.jsonl'}
PATTERNS={'glioma':r'\bgliom\w*|\bglioblastom\w*|\bgbm\b',
          'meningioma':r'\bmeningiom\w*|\bmeningeom\w*',
          'brain metastasis':r'\bmetasta\w*',
          'ischemic stroke':r'\binfarct\w*|\bisch[ae]mi\w*|\bstroke\b',
          'white matter hyperintensity':r'\bwhite(?:s)?(?:ide)?\s+(?:matter|degeneration|gliosis)|\bwhite matter|\bleukoaraiosis|small.vessel|microangiopath'}
SITES=('frontal','temporal','parietal','occipital','insular','cerebellar','thalamic','thalamus','cerebellopontine angle','basal ganglia')
SITE='|'.join(SITES)
SIDE=re.compile(rf'\b(left|right|bilateral)\s+(?:{SITE}|cerebral hemisphere|cerebellum)\b|\b({SITE})\b[^.;,]{{0,16}}\bon the (left|right)\b',re.I)
def sides(s):
    found={a or c for a,_,c in SIDE.findall(s)}
    return (found-{'bilateral'})|({'left','right'} if 'bilateral' in found else set())
def sites(s):return {'thalamus' if x=='thalamic' else x for x in re.findall(rf'\b(?:{SITE})\b',s.lower())}
def sections(s):
    match=re.fullmatch(r'\s*Findings:\s*(.*?)\s*Impression:\s*(.*?)\s*',s,re.I|re.S)
    return match.groups() if match else ('','')
def hits(s):return {d for d,p in PATTERNS.items() if re.search(p,s,re.I)}

def main():
    cases={r['case_id']:r for r in map(json.loads,(ROOT/'data/brain_mri_5domain/cases.jsonl').read_text().splitlines()) if r['split']=='test'}
    invalid=[cid for cid,r in cases.items() if all(re.sub(r'\W+','',t.lower()) in ('','none','na') for t in sections(r['report']))]
    OUT.mkdir(parents=True,exist_ok=True);summary={'test_cases':199,'invalid_reference':invalid,'models':{}};details=[]
    for name,path in MODELS.items():
        predictions={r['case_id']:r['prediction'] for r in map(json.loads,(ROOT/path).read_text().splitlines())}
        assert set(cases)==set(predictions)
        c=Counter();bydomain={d:Counter() for d in PATTERNS}
        for cid,row in cases.items():
            rf,ri=sections(row['report']);pf,pi=sections(predictions[cid]);domain=row['domain']
            if cid in invalid:
                label='invalid_reference'
            elif len(hits(ri))!=1:
                label='reference_disease_unspecified';c[label]+=1
            else:
                truth=next(iter(hits(ri)));pred=hits(pi)
                # All unmatched latest-model impressions were inspected. Extra diagnoses:
                other=bool(re.search(r'hemorrhag|infectious|inflammatory|malignant tumou?r',pi,re.I))
                if not pred:
                    label='wrong_other_disease' if other and truth not in ('glioma','meningioma','brain metastasis') else 'disease_unspecified'
                elif truth in pred:
                    label='correct_type_with_extra_diagnosis' if len(pred)>1 else 'correct_type'
                elif len(pred)>1:label='wrong_differential'
                else:label='wrong_type'
                c[label]+=1;bydomain[truth][label]+=1
            if cid not in invalid:
                # No global normal diagnosis found in an exhaustive scan of impression text;
                # a normal midline, ventricles, etc. is not an overall normal diagnosis.
                normal=bool(re.fullmatch(r'\s*(?:normal (?:brain|mri|study)|no (?:acute )?intracranial abnormalit(?:y|ies))[.!\s]*',pi,re.I))
                if normal:c['explicit_normal_diagnosis']+=1
            rs,ps=sides(rf.lower()),sides(pf.lower());rt,pt=sites(rf),sites(pf)
            side_bad=bool(rs and rs!=ps);site_bad=bool(rt and rt!=pt)
            if rs:c['side_eligible']+=1;c['side_mismatch']+=side_bad
            if rt:c['site_eligible']+=1;c['site_mismatch']+=site_bad
            if rs or rt:c['position_eligible']+=1;c['position_mismatch']+=side_bad or site_bad
            if rs and ps and rs.isdisjoint(ps):c['side_disjoint']+=1
            if rt and pt and rt.isdisjoint(pt):c['site_disjoint']+=1
            details.append({'model':name,'case_id':cid,'domain':domain,'diagnosis_status':label,'side_mismatch':side_bad,
                            'site_mismatch':site_bad,'reference_sides':','.join(sorted(rs)),'generated_sides':','.join(sorted(ps)),
                            'reference_sites':','.join(sorted(rt)),'generated_sites':','.join(sorted(pt)),
                            'reference':row['report'],'prediction':predictions[cid]})
        summary['models'][name]={'counts':dict(c),'by_reference_disease':{d:dict(v) for d,v in bydomain.items()}}
        print(name,json.dumps(dict(c)))
    summary['scope']={'diagnosis':'Impression disease categories compared to explicit reference Impression, with spelling normalization. Valid references198; explicit diagnostic type197; no normal-control reports. Wrong-other/differential latest outputs manually inspected. Not a complete clinical adjudication.',
                      'location':'Existing lexical screening: Findings laterality and region mention set equality. Mismatch includes omitted/additional regions, and is NOT a confirmed anatomical error count. No localization masks or atlas used.',
                      'normal':'No explicit global normal diagnosis among latest generated reports. No valid normal references: false positives not estimable.',
                      'warning':'Original epoch3 may contain additional unmatched diagnosis forms; included for secondary screening only.'}
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (OUT/'case_details.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)

if __name__=='__main__':main()

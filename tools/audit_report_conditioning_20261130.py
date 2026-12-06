"""CPU-only output reassignment diagnostic; this is NOT an input ablation."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from nltk.translate.bleu_score import corpus_bleu
from rouge_score.rouge_scorer import RougeScorer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/report_conditioning_audit_20261130'

def read(path):
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]

def norm(text):
    return ' '.join(re.findall(r'[a-z0-9]+', text.lower()))

def main():
    rows = read(ROOT / 'data/brain_mri_5domain/cases.jsonl')
    test = [r for r in rows if r['split'] == 'test']
    train = [r for r in rows if r['split'] == 'train']
    splits = {s: {r['patient_id'] for r in rows if r['split'] == s} for s in ('train','val','test')}
    refs = [[r['report'].lower().split()] for r in test]
    scorer = RougeScorer(['rougeL'], use_stemmer=True)
    def metrics(pred):
        return {'BLEU-4': 100*corpus_bleu(refs, [p.lower().split() for p in pred]),
                'ROUGE-L': 100*mean(scorer.score(r['report'], p)['rougeL'].fmeasure for r,p in zip(test,pred))}
    groups = defaultdict(list)
    for i,r in enumerate(test):
        groups[r['domain']].append(i)
    train_text = {norm(r['report']) for r in train}
    result = {'scope': 'Existing generated reports reassigned among different patients. Not regenerated with swapped images. Five seeds, percentages.',
              'patient_overlap': {a+'_'+b: len(splits[a]&splits[b]) for a,b in [('train','val'),('train','test'),('val','test')]},
              'test_reference_exact_train_matches': sum(norm(r['report']) in train_text for r in test),
              'sequence_names_by_domain': {d: dict(Counter('|'.join(r.get('sequence_names',[])) for r in rows if r['domain']==d)) for d in groups},
              'arms': {}}
    paths = {'neither':'factorial_ablation_20261123/test_predictions.jsonl',
             'both':'localizer_ablation_20261122/localized_adm/test_predictions.jsonl'}
    for arm,path in paths.items():
        lookup = {r['case_id']:r['prediction'] for r in read(ROOT/'results'/path)}
        assert set(lookup) == {r['case_id'] for r in test}
        pred = [lookup[r['case_id']] for r in test]
        audit = {'matched': metrics(pred), 'unique_reports':len(set(map(norm,pred))),
                 'generated_exact_train_matches':sum(norm(p) in train_text for p in pred)}
        for condition,blocks in [('within_domain',list(groups.values())), ('all_domains',[list(range(len(test)))])]:
            scores = []
            for seed in range(5):
                rng = random.Random(seed)
                perm = list(range(len(test)))
                for block in blocks:
                    while True:
                        dest = block.copy(); rng.shuffle(dest)
                        if all(test[a]['patient_id'] != test[b]['patient_id'] for a,b in zip(block,dest)):
                            break
                    for a,b in zip(block,dest): perm[a] = b
                scores.append(metrics([pred[j] for j in perm]))
            audit[condition+'_output_shuffle'] = {k:{'mean':mean(s[k] for s in scores),'min':min(s[k] for s in scores),'max':max(s[k] for s in scores)} for k in scores[0]}
        result['arms'][arm] = audit
        print(arm, json.dumps(audit), flush=True)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='arms'},ensure_ascii=False))

if __name__ == '__main__':
    main()

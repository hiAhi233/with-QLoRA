"""Isolated visual/semantic source ablation; original pipeline files are unchanged."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TAG = 'evidence_source_ablation_20261130'
EXP = Path('experiments') / TAG
OUT = Path('results') / TAG
CACHE = 'caches/localizer_ablation_20261122/uniform_raw'
MANIFEST = 'data/brain_mri_5domain/cases.jsonl'


def install_model():
    import torch
    from torch import nn
    from report_pipeline import runner
    from report_pipeline.model import ReportModel, context_limit

    class SourceModel(ReportModel):
        def set_stage(self, stage):
            super().set_stage(stage)
            if not self.config.get('use_visual', True):
                self.visual.requires_grad_(False)
                self.position.requires_grad_(False)
            if not self.config['use_semantic']:
                self.semantic.requires_grad_(False)
            if not self.config.get('use_visual', True) and not self.config['use_semantic']:
                self.type_embedding.requires_grad_(False)

        def assemble(self, batch, include_targets=True):
            device = self.type_embedding.device
            emb = self.lm.get_input_embeddings()
            visual = semantic = None
            if self.config.get('use_visual', True):
                visual = (self.visual(batch['visual'].to(device))
                          + self.position(batch['positions'].to(device)) + self.type_embedding[0])
            if self.config['use_semantic']:
                semantic = (self.semantic(batch['semantic'].to(device)) + self.type_embedding[1]) * batch['scores'].to(device)[..., None]
            embeddings, labels = [], []
            suffixes = batch.get('prompt_suffix', [[] for _ in batch['prompt']])
            for i, prompt in enumerate(batch['prompt']):
                prefix = [emb(torch.tensor(prompt, device=device, dtype=torch.long))]
                if visual is not None:
                    prefix.append(visual[i, batch['visual_mask'][i].to(device)])
                if semantic is not None:
                    prefix.append(semantic[i])
                prefix.append(emb(torch.tensor(suffixes[i], device=device, dtype=torch.long)))
                prefix = torch.cat(prefix)
                target = torch.tensor(batch['target'][i] if include_targets else [], device=device, dtype=torch.long)
                value = torch.cat([prefix, emb(target)])
                if len(value) > context_limit(self.lm, self.config):
                    raise ValueError('Context exceeded')
                embeddings.append(value)
                labels.append(torch.cat([torch.full((len(prefix),), -100, device=device, dtype=torch.long), target]))
            lengths = torch.tensor(list(map(len, embeddings)), device=device)
            return {'inputs_embeds': nn.utils.rnn.pad_sequence(embeddings, batch_first=True).to(emb.weight.dtype),
                    'attention_mask': (torch.arange(int(lengths.max()), device=device)[None] < lengths[:, None]).long(),
                    'labels': nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)}

    runner.ReportModel = SourceModel


def prepare():
    from report_pipeline.data import load_report_cases, read_json, write_json
    rows = load_report_cases(MANIFEST)
    assert Counter(r['split'] for r in rows) == {'train':702,'val':94,'test':199}
    base = read_json('configs/report_biomistral_five_domain.json')
    parents = {'B_visual': ('runs/factorial_ablation_20261123/joint/best.pt', False),
               'D_visual_semantic': ('runs/localizer_ablation_20261122/uniform_raw/joint/best.pt', True)}
    import torch
    for arm, (path, semantic) in parents.items():
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert state['config'] == {**base,'use_semantic':semantic}, arm
        assert state['cache_identity'] == hashlib.sha256((Path(CACHE)/'identity.json').read_bytes()).hexdigest(), arm
        del state
    for arm,semantic in [('A_language',False),('C_semantic',True)]:
        write_json(EXP/f'{arm}.json', {**base, 'use_visual':False, 'use_semantic':semantic})
    write_json(EXP/'protocol.json', {
        'split':{'train':702,'val':94,'test':199}, 'cache':CACHE,
        'initialization':'Same BioMistral base; no report adapter or language warmup',
        'metadata':'Same original prompt and modality/sequence names in every arm. A is language plus common exam metadata, not unconditional language.',
        'inputs':'No visual tokens or positions in A/C. C receives image-derived concept vectors and scores only. A receives neither.',
        'training':'C: frozen-LoRA projection alignment 2 epochs then joint 3. A: no projections to align, directly LoRA 3 epochs. Same LoRA update opportunity, batch1 accumulation16, seed0, validation CE selection.',
        'reused':{k:v[0] for k,v in parents.items()},
        'comparison_scope':'Conditional on common metadata. Not a pure metadata-free 2x2 experiment. Single seed.',
    })
    return rows


def execute():
    from report_pipeline.data import write_json
    rows = prepare()
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in ('A_language','C_semantic'):
        out = OUT/arm; out.mkdir(parents=True,exist_ok=True)
        run = Path('runs')/TAG/arm
        def call(args):
            with (out/'run.log').open('a',encoding='utf-8') as f:
                subprocess.run([sys.executable,'-u','-m','tools.evidence_source_ablation','worker',*args], stdout=f,stderr=subprocess.STDOUT,check=True)
        stages = [('align',2),('joint',3)] if arm=='C_semantic' else [('joint',3)]
        for stage,epochs in stages:
            target=run/stage
            if (target/'status.json').exists(): continue
            write_json(OUT/'progress.json',{'arm':arm,'stage':stage,'updated_unix':time.time()})
            args=['train','--cache-only-manifest','--manifest',MANIFEST,'--config',str(EXP/f'{arm}.json'),
                  '--cache',CACHE,'--output',str(target),'--stage',stage,'--epochs',str(epochs),'--batch-size','1','--accumulation','16']
            if (target/'last.pt').exists(): args += ['--resume',str(target/'last.pt')]
            elif stage=='joint' and arm=='C_semantic': args += ['--initialize',str(run/'align/best.pt')]
            call(args)
        write_json(OUT/'progress.json',{'arm':arm,'stage':'generate','updated_unix':time.time()})
        call(['generate','--cache-only-manifest','--manifest',MANIFEST,'--split','test','--checkpoint',str(run/'joint/best.pt'),
              '--cache',CACHE,'--output',str(out/'test_predictions.jsonl'),'--max-new-tokens','256','--resume'])
        from tools.compare_report_sections import read_predictions
        from tools.semantic_report_ablation import measure
        test=[r for r in rows if r['split']=='test']
        pred=read_predictions(out/'test_predictions.jsonl',{r['case_id']:r for r in test})
        domains=sorted({r['domain'] for r in rows})
        scores={'all':measure(test,pred,domains),'scale':'0..1',
                'domains':{d:measure([r for r in test if r['domain']==d],pred,domains) for d in domains}}
        write_json(out/'metrics.json',scores)
        write_json(out/'checkpoint.json',{'path':str(run/'joint/best.pt'),'sha256':hashlib.sha256((run/'joint/best.pt').read_bytes()).hexdigest()})
        print(arm, scores['all']['BLEU-4'],scores['all']['ROUGE-L'],flush=True)
    write_json(OUT/'progress.json',{'complete':True,'updated_unix':time.time()})


if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    action=sys.argv[1]
    if action=='worker':
        install_model()
        sys.argv=[sys.argv[0],*sys.argv[2:]]
        from report_pipeline.__main__ import main
        main()
    elif action=='prepare': prepare()
    elif action=='run': execute()
    else: raise ValueError(action)

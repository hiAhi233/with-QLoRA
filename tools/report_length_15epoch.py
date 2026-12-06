"""Continue two matched report arms from epoch 3 to 15, retaining optimizer/RNG."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

TAG='report_length_15epoch_20261130'
EXP=Path('experiments')/TAG
OUT=Path('results')/TAG
RUN=Path('runs')/TAG
MANIFEST='data/brain_mri_5domain/cases.jsonl'
ARMS={
    'visual_raw':('runs/factorial_ablation_20261123/joint','uniform_raw',False),
    'full':('runs/localizer_ablation_20261122/localized_adm/joint','localized_adm',True),
}


def prepare():
    import torch
    from collections import Counter
    from report_pipeline.data import load_report_cases,write_json,fingerprint
    rows=load_report_cases(MANIFEST)
    assert Counter(r['split'] for r in rows)=={'train':702,'val':94,'test':199}
    assert shutil.disk_usage('.').free>2*1024**3,'Need 2 GiB free for new checkpoints'
    EXP.mkdir(parents=True,exist_ok=True)
    records={}
    for name,(parent,cache,semantic) in ARMS.items():
        source=Path(parent)/'last.pt'
        state=torch.load(source,map_location='cpu',weights_only=True)
        assert state['epoch']==3 and state['stage']=='joint'
        assert 'optimizer' in state and state['cuda_rng']
        assert state['batch_size']==1 and state['accumulation']==16
        assert state['config']['use_semantic']==semantic
        cachepath=f'caches/localizer_ablation_20261122/{cache}'
        cachehash=hashlib.sha256((Path(cachepath)/'identity.json').read_bytes()).hexdigest()
        assert cachehash==state['cache_identity']
        assert state['training_identity']==fingerprint({'stage':'joint','cache':cachehash,'cases':rows})
        # Only the stopping policy changes; all tensors, optimizer and RNG stay intact.
        old_config=dict(state['config'])
        state['config']={**old_config,'early_stopping_patience':0}
        write_json(EXP/f'{name}.json',state['config'])
        target=RUN/name/'joint';target.mkdir(parents=True,exist_ok=True)
        seed=target/'resume_epoch3.pt'
        if not seed.exists():torch.save(state,seed)
        if not (target/'best.pt').exists():
            best=torch.load(Path(parent)/'best.pt',map_location='cpu',weights_only=True)
            best['config']=state['config']
            torch.save(best,target/'best.pt')
        records[name]={'parent':str(source),'parent_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
                       'starting_epoch':3,'target_epoch':15,'cache':cachepath,
                       'changed_config':{'early_stopping_patience':[old_config['early_stopping_patience'],0]}}
        del state
    write_json(EXP/'protocol.json',{
        'arms':records,'seed':0,'split':{'train':702,'val':94,'test':199},
        'training':'Original 2 projection alignment epochs retained. Resume joint epoch3 including optimizer and RNG, continue through joint epoch15. No early stopping in this fixed-length diagnostic.',
        'selection':'Keep best validation token CE checkpoint (including original epoch3 best). Also retain epochs5,10,15. Test metrics do not select checkpoints.',
        'generation':'199 test cases from validation-best and epoch15 checkpoints (reuse identical output if same epoch). Original greedy max256 settings.',
        'preservation':'Original runs/configs/checkpoints are unchanged. New stopping policy recorded in copied resume metadata.',
    })
    return rows


def worker():
    from report_pipeline import runner
    from report_pipeline.data import write_json
    original=runner.save_checkpoint
    def save(path,state):
        original(path,state)
        if Path(path).name=='last.pt':
            write_json(Path(path).parent/'current_epoch.json',{'epoch':state['epoch'],'val_loss':state['history'][-1]['val_loss'],'updated_unix':time.time()})
            if state['epoch'] in (5,10,15):
                original(Path(path).parent/f'epoch{state["epoch"]}.pt',{k:v for k,v in state.items() if k!='optimizer'})
    runner.save_checkpoint=save
    sys.argv=[sys.argv[0],*sys.argv[2:]]
    from report_pipeline.__main__ import main
    main()


def execute():
    from report_pipeline.data import write_json,read_json
    rows=prepare();OUT.mkdir(parents=True,exist_ok=True)
    def call(name,args):
        folder=OUT/name;folder.mkdir(parents=True,exist_ok=True)
        with (folder/'run.log').open('a',encoding='utf-8') as stream:
            subprocess.run([sys.executable,'-u','-m','tools.report_length_15epoch','worker',*args],stdout=stream,stderr=subprocess.STDOUT,check=True)
    # Finish both training arms before test generation.
    for name,(_,cache,_) in ARMS.items():
        target=RUN/name/'joint'
        if (target/'status.json').exists():
            assert read_json(target/'status.json')['epochs_completed']==15
            continue
        write_json(OUT/'progress.json',{'arm':name,'stage':'train_to_epoch15','updated_unix':time.time()})
        resume=target/('last.pt' if (target/'last.pt').exists() else 'resume_epoch3.pt')
        call(name,['train','--cache-only-manifest','--manifest',MANIFEST,'--config',str(EXP/f'{name}.json'),
                   '--cache',f'caches/localizer_ablation_20261122/{cache}','--output',str(target),
                   '--stage','joint','--epochs','15','--batch-size','1','--accumulation','16','--resume',str(resume)])
    import torch
    from tools.semantic_report_ablation import measure
    from tools.compare_report_sections import read_predictions
    test=[r for r in rows if r['split']=='test'];cases={r['case_id']:r for r in test}
    domains=sorted({r['domain'] for r in rows});summaries={}
    for name,(_,cache,_) in ARMS.items():
        target=RUN/name/'joint';best=torch.load(target/'best.pt',map_location='cpu',weights_only=True)
        best_epoch=best['epoch'];del best
        for label,checkpoint in [('validation_best',target/'best.pt'),('epoch15',target/'epoch15.pt')]:
            folder=OUT/name/label;folder.mkdir(parents=True,exist_ok=True)
            predictions=folder/'test_predictions.jsonl'
            write_json(OUT/'progress.json',{'arm':name,'stage':'generate','checkpoint':label,'updated_unix':time.time()})
            earlier=OUT/name/'validation_best/test_predictions.jsonl'
            if label=='epoch15' and best_epoch==15 and earlier.exists():
                if not predictions.exists():shutil.copy2(earlier,predictions)
            else:
                call(name,['generate','--cache-only-manifest','--manifest',MANIFEST,'--split','test',
                           '--checkpoint',str(checkpoint),'--cache',f'caches/localizer_ablation_20261122/{cache}',
                           '--output',str(predictions),'--max-new-tokens','256','--resume'])
            lookup=read_predictions(predictions,cases)
            scores={'scale':'0..1','selected_epoch':best_epoch if label=='validation_best' else 15,
                    'all':measure(test,lookup,domains),'domains':{d:measure([r for r in test if r['domain']==d],lookup,domains) for d in domains}}
            write_json(folder/'metrics.json',scores)
            write_json(folder/'checkpoint.json',{'path':str(checkpoint),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
            summaries[name+'/'+label]=scores
            print(name,label,scores['selected_epoch'],scores['all']['BLEU-4'],scores['all']['ROUGE-L'],flush=True)
    write_json(OUT/'comparison.json',summaries)
    write_json(OUT/'progress.json',{'complete':True,'updated_unix':time.time()})


if __name__=='__main__':
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    if sys.argv[1]=='worker':worker()
    elif sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='run':execute()
    elif sys.argv[1]=='launch':
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'driver.log').open('a',encoding='utf-8') as stream:
            process=subprocess.Popen([sys.executable,'-u','-m','tools.report_length_15epoch','run'],
                                     stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        (OUT/'launch.json').write_text(json.dumps({'pid':process.pid,'started_unix':time.time()}))
        print('Started driver PID',process.pid,flush=True)
    else:raise ValueError(sys.argv[1])

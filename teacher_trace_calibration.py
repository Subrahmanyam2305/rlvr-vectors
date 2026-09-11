"""Final bounded candidate: scalar calibration on answer-verified RLVR traces."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer

import transfer_calibration as tc
from detector_transfer import read, sha, now
from base_target_transfer import result, baseline_boxed, advance
from audit_source_training_overlap import normalize
from analyze_transfer_calibration import paired
from shared_eval import make_prompt, extract_boxed, answers_match

ROOT = tc.ROOT
OUT = ROOT/'outputs/teacher_trace_calibration'
DATA = ROOT/'data/teacher_trace_calibration'
MERGED = OUT/'disposable_merged'
MODES = ('svd','random','math_basis')
REVISIONS = {'teacher':'776538c8f719ab2f40085ad6839a02e861eee796',
             'target':'989aa7980e4cf806f80c7fef2b1adb7bc71aa306'}


def model_path(role):
    return Path(snapshot_download(tc.MODELS[role],revision=REVISIONS[role],local_files_only=True,
                                  allow_patterns=['*.json','*.safetensors','*.txt']))


def original_records():
    return [{**p,'source_split':split,'source_index':i}
            for split in ('train','dev_loss') for i,p in enumerate(read(tc.DATA/f'{split}.json'))]


def prepare():
    import pandas as pd
    OUT.mkdir(parents=True,exist_ok=True)
    DATA.mkdir(parents=True,exist_ok=True)
    if (OUT/'development_lock.json').exists():
        verify()
        return
    original=read(tc.DATA/'manifest.json')
    excluded_rows=tc.load_math500_split('all')
    for split in ('train','dev_loss','fresh_test'): excluded_rows+=read(tc.DATA/f'{split}.json')
    for study in ('detector_transfer','base_target_transfer'):
        excluded_rows+=read(ROOT/f'data/{study}/reserve_test.json')
    excluded={tc.problem_id(p['problem']) for p in excluded_rows}
    norms={hashlib.sha256(normalize(p['problem']).encode()).hexdigest() for p in excluded_rows}
    norms.update(read(tc.OUT/'source_training_overlap_audit.json')['source_normalized_hashes'])
    candidates=[]
    info=HfApi().dataset_info(original['dataset'],revision=original['revision'])
    for filename in sorted(x.rfilename for x in info.siblings if '/test-' in x.rfilename and x.rfilename.endswith('.parquet')):
        path=hf_hub_download(original['dataset'],filename,repo_type='dataset',revision=original['revision'])
        for p in pd.read_parquet(path).to_dict('records'):
            key=tc.problem_id(p['problem'])
            norm=hashlib.sha256(normalize(p['problem']).encode()).hexdigest()
            answer=tc.reference_answer(p['solution'])
            if key in excluded or norm in norms or not answer: continue
            excluded.add(key)
            norms.add(norm)
            candidates.append({**p,'answer':answer,'problem_id':key,'dataset_file':filename})
    candidates.sort(key=lambda p:tc.digest([20260913,p['problem_id']]))
    assert len(candidates)>=1000
    tc.write_json(DATA/'reserve_test.json',candidates[:1000])
    tc.write_json(DATA/'development.json',read(ROOT/'data/detector_transfer/development.json'))
    tc.write_json(DATA/'teacher_inputs.json',original_records())
    tc.write_json(DATA/'manifest.json',{'dataset':original['dataset'],'revision':original['revision'],
        'seed':20260913,'eligible_reserve':len(candidates),'reserve_n':1000,'development_n':100,
        'teacher_attempts':320,'excludes_both_previous_reserves':True,'development_is_exposed':True})
    tokenizers={role:AutoTokenizer.from_pretrained(model_path(role)) for role in REVISIONS}
    lengths=[]
    for p in original_records():
        ids=[tok(make_prompt(tok,p['problem']),add_special_tokens=False)['input_ids'] for tok in tokenizers.values()]
        assert ids[0]==ids[1], 'Teacher/student native prompt token IDs differ'
        lengths.append(len(ids[0]))
    assert max(lengths)+1024<=2048
    model_provenance={role:{'model':tc.MODELS[role],'revision':REVISIONS[role],
        'files_sha256':{p.name:sha(p) for p in model_path(role).iterdir()
                        if p.name.endswith(('.json','.safetensors','.txt','.jinja'))}}
        for role in REVISIONS}
    tc.write_json(OUT/'model_input_audit.json',{'models':model_provenance,
        'teacher_student_prompt_ids_identical':True,'n_prompts':320,'maximum_teacher_prompt_tokens':max(lengths)})
    files=[ROOT/n for n in ('teacher_trace_calibration.py','teacher_trace_protocol.md',
        'test_teacher_trace_calibration.py','run_teacher_trace_calibration.sh','transfer_calibration.py',
        'shared_eval.py','detector_transfer.py','base_target_transfer.py','analyze_transfer_calibration.py',
        'audit_source_training_overlap.py')]
    files += [DATA/f'{s}.json' for s in ('reserve_test','development','teacher_inputs','manifest')]
    files += [tc.OUT/n for n in ('rank1_factors.pt','math_basis_factors.pt','source_training_overlap_audit.json',
                               'fresh_test_baseline_vllm/result.json')]
    files += [OUT/'model_input_audit.json',ROOT/'outputs/detector_transfer/development_decision.json',
              ROOT/'outputs/base_target_transfer/development_lock.json']
    tc.write_json(OUT/'development_lock.json',{'created_at':now(),
        'known_outcomes':'Original Instruct MATH and fixed-input development failures; original GSM8K and base-target development outcomes uninspected',
        'sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},
        'joint_family':'Original six plus four base-target fresh contrasts if advanced plus four teacher-trace fresh contrasts if advanced'})
    print('Final teacher-trace protocol and independent MATH reserve locked',flush=True)


def verify():
    for name,value in read(OUT/'development_lock.json')['sha256'].items(): assert sha(ROOT/name)==value,name


def teacher():
    verify()
    import vllm
    directory=OUT/'teacher'
    directory.mkdir(exist_ok=True)
    records=read(DATA/'teacher_inputs.json')
    manifest={'teacher_revision':REVISIONS['teacher'],'data_sha256':sha(DATA/'teacher_inputs.json'),
        'development_lock_sha256':sha(OUT/'development_lock.json'),'n':320,'dtype':'float16',
        'vllm_version':vllm.__version__,'max_new_tokens':1024,'batch_size':1,'max_num_seqs':1,
        'temperature':0.,'repetition_penalty':1.1,'eos_token_ids':[151645,151643],
        'max_model_len':3072,'seed':tc.SEED}
    if (directory/'manifest.json').exists(): assert read(directory/'manifest.json')==manifest
    tc.write_json(directory/'manifest.json',manifest)
    if (directory/'result.json').exists(): return
    ip=directory/'items.jsonl'
    items=[json.loads(line) for line in ip.read_text().splitlines()] if ip.exists() else []
    assert [it['problem_id'] for it in items]==[p['problem_id'] for p in records[:len(items)]]
    tok=AutoTokenizer.from_pretrained(model_path('teacher'))
    engine=vllm.LLM(model=str(model_path('teacher')),dtype='float16',max_model_len=3072,
        gpu_memory_utilization=.22,kv_cache_memory_bytes=256*1024**2,max_num_seqs=1,
        max_num_batched_tokens=3072,enable_prefix_caching=False,seed=tc.SEED,generation_config='vllm')
    sampling=vllm.SamplingParams(temperature=0.,max_tokens=1024,repetition_penalty=1.1,
                                stop_token_ids=[151645,151643])
    with ip.open('a',buffering=1) as handle:
        for i in range(len(items),len(records)):
            p=records[i]
            ids=tok(make_prompt(tok,p['problem']),add_special_tokens=False)['input_ids']
            gen=engine.generate([{'prompt_token_ids':ids}],sampling,use_tqdm=False)[0].outputs[0]
            response=tok.decode(gen.token_ids,skip_special_tokens=True)
            pred=extract_boxed(response)
            row={'idx':i,'problem_id':p['problem_id'],'source_split':p['source_split'],
                'source_index':p['source_index'],'gold':p['answer'],'pred':pred,
                'correct':answers_match(pred,p['answer']),'has_boxed':bool(pred),'response':response,
                'generated_tokens':len(gen.token_ids),'hit_token_limit':gen.finish_reason=='length',
                'finish_reason':gen.finish_reason}
            handle.write(json.dumps(row)+'\n')
            items.append(row)
            if (i+1)%20==0: print(f'Teacher trace attempts {i+1}/320',flush=True)
    tc.write_json(directory/'result.json',{'n':320,'items':items})


def trace_eligible(item):
    return bool(item['correct'] and item['has_boxed'] and not item['hit_token_limit']
                and item['finish_reason']=='stop' and item['generated_tokens']<1024)


def retained_training_count(n):
    return 4*(n//4)


def curate():
    verify()
    records=read(DATA/'teacher_inputs.json')
    items=read(OUT/'teacher/result.json')['items']
    assert len(items)==len(records)==320
    assert items==[json.loads(line) for line in (OUT/'teacher/items.jsonl').read_text().splitlines()]
    selected={'train':[],'dev_loss':[]}
    for i,(p,it) in enumerate(zip(records,items)):
        assert it['idx']==i and p['problem_id']==it['problem_id'] and p['answer']==it['gold']
        assert p['source_split']==it['source_split'] and p['source_index']==it['source_index']
        assert it['pred']==extract_boxed(it['response']) and bool(it['pred'])==it['has_boxed']
        assert answers_match(it['pred'],it['gold'])==it['correct']
        if trace_eligible(it):
            selected[p['source_split']].append({**p,'solution':it['response'],
                'human_solution_sha256':hashlib.sha256(p['solution'].encode()).hexdigest(),
                'teacher_generated_tokens':it['generated_tokens'],
                'teacher_response_sha256':hashlib.sha256(it['response'].encode()).hexdigest()})
    available={s:len(v) for s,v in selected.items()}
    selected['train']=selected['train'][:retained_training_count(available['train'])]
    sufficient=len(selected['train'])>=128 and len(selected['dev_loss'])>=32
    tok=AutoTokenizer.from_pretrained(model_path('target'))
    lengths={}
    for split,rows in selected.items():
        complete=[]
        for p in rows:
            prompt=tok(make_prompt(tok,p['problem']),add_special_tokens=False)['input_ids']
            answer=tok(p['solution']+tok.eos_token,add_special_tokens=False)['input_ids']
            assert len(prompt)+len(answer)<=2048
            complete.append(len(answer))
        lengths[split]={'completion_tokens':sum(complete),'max_completion_tokens':max(complete,default=0),
                        'mean_completion_tokens':float(np.mean(complete)) if complete else None}
        tc.write_json(DATA/f'{split}.json',rows)
    audit={'created_at':now(),'sufficient_data':sufficient,'attempts':320,'eligible_before_rounding':available,
        'retained':{s:len(v) for s,v in selected.items()},'training_cap':2048,'truncated_retained_traces':0,
        'lengths':lengths,'teacher_sha256':sha(OUT/'teacher/items.jsonl'),
        'selected_sha256':{s:sha(DATA/f'{s}.json') for s in selected},
        'development_lock_sha256':sha(OUT/'development_lock.json')}
    tc.write_json(OUT/'curation_audit.json',audit)
    if not sufficient:
        tc.write_json(OUT/'development_decision.json',{'created_at':now(),'status':'data_gate_failed',
            'passes_advance_rule':False,'reserve_was_not_evaluated':True,'curation_audit':audit})
    print(json.dumps(audit,indent=2),flush=True)


def encode(tok,records):
    result=[]
    for p in records:
        prompt=tok(make_prompt(tok,p['problem']),add_special_tokens=False)['input_ids']
        completion=tok(p['solution']+tok.eos_token,add_special_tokens=False)['input_ids']
        ids=prompt+completion
        assert len(ids)<=2048 and completion
        result.append({'input_ids':torch.tensor([ids],device='cuda'),
                       'labels':torch.tensor([[-100]*len(prompt)+completion],device='cuda')})
    return result


def attach(model,mode):
    model.requires_grad_(False)
    fs=torch.load(tc.OUT/('math_basis_factors.pt' if mode=='math_basis' else 'rank1_factors.pt'),weights_only=True)
    generator=torch.Generator().manual_seed(tc.SEED)
    adapters={}
    for name,f in sorted(fs.items()):
        a=tc.CalibratedLinear(model.get_submodule(name),f,mode=='random',generator)
        parent,child=name.rsplit('.',1)
        setattr(model.get_submodule(parent),child,a)
        adapters[name]=a
    assert len(adapters)==196
    return adapters


def fit_lock(create=False):
    verify()
    audit=read(OUT/'curation_audit.json')
    assert audit['sufficient_data']
    for s,value in audit['selected_sha256'].items(): assert sha(DATA/f'{s}.json')==value
    cfg={'development_lock_sha256':sha(OUT/'development_lock.json'),
         'curation_audit_sha256':sha(OUT/'curation_audit.json'),'selected_sha256':audit['selected_sha256'],
         'torch':torch.__version__,'transformers':__import__('transformers').__version__}
    path=OUT/'fit_lock.json'
    if create and not path.exists(): tc.write_json(path,{'created_at':now(),'configuration':cfg})
    assert read(path)['configuration']==cfg


def train(mode):
    fit_lock(create=True)
    destination=OUT/f'fit_{mode}.json'
    if destination.exists():
        assert read(destination)['fit_lock_sha256']==sha(OUT/'fit_lock.json')
        return
    tc.seed_all()
    started=time.monotonic()
    model,tok,revision=tc.load_model()
    assert revision==REVISIONS['target']
    adapters=attach(model,mode)
    params=[a.coefficient for a in adapters.values()]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad)==196
    encoded=encode(tok,read(DATA/'train.json'))
    dev=encode(tok,read(DATA/'dev_loss.json'))
    assert len(encoded)>=128 and len(encoded)%4==0 and len(dev)>=32
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False
    opt=torch.optim.Adam(params,lr=.05)
    history=[{'epoch':0,'dev_loss':tc.completion_loss(model,dev),'coefficients':tc.coefficients(adapters)}]
    if mode!='svd': assert abs(history[0]['dev_loss']-read(OUT/'fit_svd.json')['history'][0]['dev_loss'])<1e-5
    order,order_hashes=list(range(len(encoded))),[]
    for epoch in (1,2):
        random.Random(tc.SEED+epoch).shuffle(order)
        order_hashes.append(tc.digest(order))
        model.train()
        opt.zero_grad()
        losses=[]
        for pos,idx in enumerate(order):
            loss=model(**encoded[idx],use_cache=False).loss
            assert torch.isfinite(loss)
            (loss/4*4096).backward()
            losses.append(float(loss.detach()))
            if (pos+1)%4==0:
                for p in params:
                    assert p.grad is not None
                    p.grad.div_(4096)
                norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for p in params: p.clamp_(-4,4)
                opt.zero_grad()
            if (pos+1)%32==0: print(f'Teacher-calibrated {mode} epoch {epoch}: {pos+1}/{len(order)} loss={np.mean(losses[-32:]):.4f}',flush=True)
        history.append({'epoch':epoch,'train_loss':float(np.mean(losses)),
                        'dev_loss':tc.completion_loss(model,dev),'coefficients':tc.coefficients(adapters)})
        tc.write_json(OUT/f'fit_{mode}_progress.json',history)
        print(mode,'epoch',epoch,'dev',history[-1]['dev_loss'],flush=True)
    selected=min(history,key=lambda h:(h['dev_loss'],h['epoch']))
    tc.write_json(destination,{'mode':mode,'created_at':now(),'model_revision':revision,
        'fit_lock_sha256':sha(OUT/'fit_lock.json'),'n_train':len(encoded),'n_dev':len(dev),
        'trainable_scalars':196,'frozen_direction_entries':1154048,'lr':.05,'epochs':2,
        'loss_scale':4096,'seed':tc.SEED,'epoch_order_sha256':order_hashes,'selected':selected,'history':history,
        'elapsed_seconds':time.monotonic()-started})


def lock_selected():
    fit_lock()
    fits={m:read(OUT/f'fit_{m}.json') for m in MODES}
    cfg={m:{'fit_sha256':sha(OUT/f'fit_{m}.json'),'selected':f['selected']} for m,f in fits.items()}
    path=OUT/'selected_fits_lock.json'
    if not path.exists(): tc.write_json(path,{'created_at':now(),'configuration':cfg})
    assert read(path)['configuration']==cfg


def merge(mode):
    lock_selected()
    fit=read(OUT/f'fit_{mode}.json')
    if MERGED.exists():
        assert (MERGED/'owned_by_teacher_trace_calibration').exists()
        shutil.rmtree(MERGED)
    MERGED.mkdir()
    (MERGED/'owned_by_teacher_trace_calibration').write_text('Regenerable from saved scalar fits and frozen factors.\n')
    model,tok,revision=tc.load_model()
    assert revision==REVISIONS['target']
    adapters=attach(model,mode)
    tc.set_coefficients(adapters,fit['selected']['coefficients'])
    dev=encode(tok,read(DATA/'dev_loss.json'))
    adapter_nll=tc.completion_loss(model,dev)
    assert abs(adapter_nll-fit['selected']['dev_loss'])<1e-5
    tc.merge_adapters(model,adapters)
    merged_nll=tc.completion_loss(model,dev)
    assert abs(adapter_nll-merged_nll)<.002
    assert model.lm_head.weight.data_ptr()==model.model.embed_tokens.weight.data_ptr()
    model.save_pretrained(MERGED,safe_serialization=True)
    tok.save_pretrained(MERGED)
    state,checked=model.state_dict(),[]
    for path in MERGED.glob('*.safetensors'):
        with safe_open(str(path),framework='pt',device='cpu') as sf:
            for key in sf.keys():
                assert torch.equal(sf.get_tensor(key),state[key].detach().cpu()),key
                checked.append(key)
    assert set(checked)==set(dict(model.named_parameters()))
    audit={'mode':mode,'fit_sha256':sha(OUT/f'fit_{mode}.json'),'adapter_dev_nll':adapter_nll,
        'merged_dev_nll':merged_nll,'merge_nll_change':merged_nll-adapter_nll,'saved_tensors_verified':len(checked),
        'saved_sha256':{p.name:sha(p) for p in MERGED.glob('*.safetensors')}}
    tc.write_json(OUT/f'merge_audit_{mode}.json',audit)
    tc.write_json(MERGED/'intervention.json',audit)


def evaluate(mode):
    lock_selected()
    import vllm
    audit=read(OUT/f'merge_audit_{mode}.json')
    assert read(MERGED/'intervention.json')==audit
    for name,value in audit['saved_sha256'].items(): assert sha(MERGED/name)==value
    data=read(DATA/'development.json')
    directory=OUT/f'development_{mode}'
    directory.mkdir(exist_ok=True)
    manifest={'mode':mode,'n':100,'dataset_sha256':sha(DATA/'development.json'),
        'selected_fits_lock_sha256':sha(OUT/'selected_fits_lock.json'),'merge_audit_sha256':sha(OUT/f'merge_audit_{mode}.json'),
        'vllm_version':vllm.__version__,'dtype':'float16','max_new_tokens':1024,'batch_size':1,
        'max_num_seqs':1,'temperature':0.,'repetition_penalty':1.1,'eos_token_ids':[151645,151643],
        'max_model_len':3072,'seed':tc.SEED}
    if (directory/'manifest.json').exists(): assert read(directory/'manifest.json')==manifest
    tc.write_json(directory/'manifest.json',manifest)
    if (directory/'result.json').exists(): return
    ip=directory/'items.jsonl'
    items=[json.loads(line) for line in ip.read_text().splitlines()] if ip.exists() else []
    assert [it['problem_id'] for it in items]==[p['problem_id'] for p in data[:len(items)]]
    tok=AutoTokenizer.from_pretrained(MERGED)
    engine=vllm.LLM(model=str(MERGED),dtype='float16',max_model_len=3072,gpu_memory_utilization=.22,
        kv_cache_memory_bytes=256*1024**2,max_num_seqs=1,max_num_batched_tokens=3072,
        enable_prefix_caching=False,seed=tc.SEED,generation_config='vllm')
    sampling=vllm.SamplingParams(temperature=0.,max_tokens=1024,repetition_penalty=1.1,
                                 stop_token_ids=[151645,151643])
    with ip.open('a',buffering=1) as handle:
        for i in range(len(items),len(data)):
            p=data[i]
            ids=tok(make_prompt(tok,p['problem']),truncation=True,max_length=2048)['input_ids']
            gen=engine.generate([{'prompt_token_ids':ids}],sampling,use_tqdm=False)[0].outputs[0]
            response=tok.decode(gen.token_ids,skip_special_tokens=True)
            pred=extract_boxed(response)
            it={'idx':i,'problem_id':p['problem_id'],'gold':p['answer'],'pred':pred,
                'correct':answers_match(pred,p['answer']),'has_boxed':bool(pred),'response':response,
                'generated_tokens':len(gen.token_ids),'hit_token_limit':gen.finish_reason=='length'}
            handle.write(json.dumps(it)+'\n')
            items.append(it)
            if (i+1)%25==0: print(f'Teacher-calibrated development {mode}: {i+1}/100',flush=True)
    tc.write_json(directory/'result.json',result(items))


def analyze():
    lock_selected()
    data=read(DATA/'development.json')
    baseline=read(tc.OUT/'fresh_test_baseline_vllm/result.json')['items'][:100]
    results={'baseline':result(baseline)}
    results.update({m:read(OUT/f'development_{m}/result.json') for m in MODES})
    for mode,r in results.items():
        assert r['total']==len(r['items'])==100 and r['correct']==sum(it['correct'] for it in r['items'])
        if mode!='baseline': assert r['items']==[json.loads(line) for line in (OUT/f'development_{mode}/items.jsonl').read_text().splitlines()]
        for p,it in zip(data,r['items']):
            assert p['problem_id']==it['problem_id'] and p['answer']==it['gold']
            assert it['pred']==extract_boxed(it['response']) and bool(it['pred'])==it['has_boxed']
            assert answers_match(it['pred'],it['gold'])==it['correct']
    subset=baseline_boxed(results)
    strip=lambda r:{k:v for k,v in r.items() if k!='items'}
    summary={'created_at':now(),'status':'development_only','passes_advance_rule':advance(results),
        'results':{m:strip(r) for m,r in results.items()},'baseline_boxed_subset':{m:strip(r) for m,r in subset.items()},
        'comparisons_descriptive_only':{f'svd_vs_{m}':paired(results[m],results['svd']) for m in ('baseline','random','math_basis')},
        'baseline_boxed_comparison_descriptive_only':paired(subset['baseline'],subset['svd']),
        'regraded_responses':400,'reserve_was_not_evaluated':True,'curation_audit_sha256':sha(OUT/'curation_audit.json'),
        'raw_sha256':{m:sha(OUT/f'development_{m}/items.jsonl') for m in MODES},
        'selected_fits_lock_sha256':sha(OUT/'selected_fits_lock.json')}
    tc.write_json(OUT/'development_decision.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','teacher','curate','eligible','train','lock','merge','evaluate','analyze'])
    parser.add_argument('--mode',choices=MODES,default='svd')
    args=parser.parse_args()
    if not os.environ.get('HF_TOKEN'): raise RuntimeError('Export HF_TOKEN before running scripts')
    torch.set_num_threads(2)
    if args.command=='eligible': raise SystemExit(0 if read(OUT/'curation_audit.json')['sufficient_data'] else 2)
    if args.command=='lock': lock_selected()
    elif args.command in ('train','merge','evaluate'): globals()[args.command](args.mode)
    else: globals()[args.command]()

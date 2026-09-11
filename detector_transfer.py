"""Prospectively bounded fixed-input-direction development experiment."""
import argparse
from datetime import datetime, timezone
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
from torch import nn
from safetensors import safe_open
from huggingface_hub import HfApi, hf_hub_download

import transfer_calibration as tc
from audit_source_training_overlap import normalize
from shared_eval import make_prompt, extract_boxed, answers_match, wilson_ci
from analyze_transfer_calibration import paired

ROOT = tc.ROOT
OUT = ROOT / 'outputs/detector_transfer'
DATA = ROOT / 'data/detector_transfer'
MODES = ('svd', 'random', 'math_basis')
MERGED = OUT / 'disposable_merged'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8*1024**2), b''):
            h.update(block)
    return h.hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if (OUT/'development_lock.json').exists():
        verify()
        return
    original = read(tc.DATA/'manifest.json')
    exposed = read(tc.DATA/'fresh_test.json')
    tc.write_json(DATA/'development.json', exposed[:100])
    prior = sum([read(tc.DATA/f'{s}.json') for s in ('train', 'dev_loss', 'fresh_test')], [])
    prior += tc.load_math500_split('all')
    excluded = {tc.problem_id(p['problem']) for p in prior}
    excluded_norm = {hashlib.sha256(normalize(p['problem']).encode()).hexdigest() for p in prior}
    excluded_norm.update(read(tc.OUT/'source_training_overlap_audit.json')['source_normalized_hashes'])
    info = HfApi().dataset_info(original['dataset'], revision=original['revision'])
    candidates = []
    for fn in sorted(x.rfilename for x in info.siblings if '/test-' in x.rfilename and x.rfilename.endswith('.parquet')):
        path = hf_hub_download(original['dataset'], fn, repo_type='dataset', revision=original['revision'])
        for p in pd.read_parquet(path).to_dict('records'):
            key = tc.problem_id(p['problem'])
            nk = hashlib.sha256(normalize(p['problem']).encode()).hexdigest()
            answer = tc.reference_answer(p['solution'])
            if key in excluded or nk in excluded_norm or not answer:
                continue
            excluded.add(key)
            excluded_norm.add(nk)
            candidates.append({**p, 'answer': answer, 'problem_id': key, 'dataset_file': fn})
    candidates.sort(key=lambda p: tc.digest([20260911, p['problem_id']]))
    assert len(candidates) >= 1000
    tc.write_json(DATA/'reserve_test.json', candidates[:1000])
    tc.write_json(DATA/'manifest.json', {'dataset': original['dataset'], 'revision': original['revision'],
        'seed': 20260911, 'eligible_reserve': len(candidates), 'development_n': 100, 'reserve_n': 1000,
        'development_is_exposed': True, 'reserve_evaluation_requires_development_advance': True})
    names = ['detector_transfer.py', 'detector_transfer_protocol.md', 'test_detector_transfer.py',
             'run_detector_development.sh', 'transfer_calibration.py',
             'shared_eval.py', 'audit_source_training_overlap.py', 'analyze_transfer_calibration.py']
    files = [ROOT/p for p in names] + [tc.DATA/f'{s}.json' for s in ('train', 'dev_loss', 'fresh_test')]
    files += [DATA/f'{s}.json' for s in ('development', 'reserve_test', 'manifest')]
    files += [tc.OUT/f for f in ('rank1_factors.pt', 'math_basis_factors.pt', 'source_training_overlap_audit.json',
                               'fit_svd.json', 'model_configuration_audit.json', 'math_first_outcome_inspection.json')]
    tc.write_json(OUT/'development_lock.json', {'created_at': now(),
        'known_outcomes': 'Original MATH1000 observed negative; original GSM8K/control outcomes uninspected',
        'sha256': {str(p.relative_to(ROOT)): sha(p) for p in files},
        'advance': {'n': 100, 'svd_minus_baseline_correct_at_least': 5, 'svd_minus_random_correct_at_least': 3}})
    print('Development protocol and fresh reserve locked', flush=True)


def verify():
    for path, value in read(OUT/'development_lock.json')['sha256'].items():
        assert sha(ROOT/path) == value, path


def factors():
    source = torch.load(tc.OUT/'rank1_factors.pt', weights_only=True)
    learned = torch.load(tc.OUT/'math_basis_factors.pt', weights_only=True)
    gen = torch.Generator().manual_seed(tc.SEED)
    result = {m: {} for m in MODES}
    for name, f in sorted(source.items()):
        torch.randn(f['u'].shape, generator=gen)  # Preserve original random sequence.
        rv = torch.randn(f['v'].shape, generator=gen)
        rv /= rv.norm()
        for mode, v in zip(MODES, (f['v'], rv, learned[name]['v'])):
            result[mode][name] = {'v': v, 'sigma': f['sigma'], 'output_dim': len(f['u'])}
    return result


def rms():
    verify()
    if (OUT/'gate_rms.json').exists():
        return
    tc.seed_all()
    model, tok, revision = tc.load_model()
    model.requires_grad_(False)
    fs, values, handles = factors(), {}, []
    for name in sorted(fs['svd']):
        vectors = torch.stack([fs[m][name]['v'] for m in MODES]).to(model.get_submodule(name).weight)
        values[name] = []
        def hook(module, args, key=name, vs=vectors):
            gates = torch.nn.functional.linear(args[0], vs)
            values[key].append(gates.float().square().mean(dim=(0, 1)).cpu())
        handles.append(model.get_submodule(name).register_forward_pre_hook(hook))
    prompts = read(tc.DATA/'train.json')
    with torch.inference_mode():
        for i, p in enumerate(prompts):
            ids = tok(make_prompt(tok, p['problem']), add_special_tokens=False, return_tensors='pt').to('cuda')
            assert ids['input_ids'].shape[1] < 1536
            model(**ids, use_cache=False)
            if (i+1) % 64 == 0:
                print(f'Prompt RMS {i+1}/256', flush=True)
    for handle in handles:
        handle.remove()
    measurements = {m: {} for m in MODES}
    for name, rows in values.items():
        assert len(rows) == 256
        r = (torch.stack(rows).mean(0)+1e-8).sqrt()
        for i, mode in enumerate(MODES):
            measurements[mode][name] = float(r[i])
    tc.write_json(OUT/'gate_rms.json', {'created_at': now(), 'target_revision': revision,
        'development_lock_sha256': sha(OUT/'development_lock.json'), 'n_training_prompts': 256,
        'measurement': 'sqrt(equal-problem mean of per-token gate squared + 1e-8)', 'rms': measurements})


class DetectorLinear(nn.Module):
    def __init__(self, base, factor, rms_value):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.register_buffer('v', (factor['v']/rms_value).to(base.weight))
        self.sigma = factor['sigma']
        self.output = nn.Parameter(torch.zeros(base.out_features, dtype=torch.float32, device=base.weight.device))

    def forward(self, x):
        gate = torch.nn.functional.linear(x, self.v[None])
        return self.base(x) + gate * (self.output*self.sigma).to(x.dtype)


def attach(model, mode):
    fs = factors()[mode]
    scales = read(OUT/'gate_rms.json')['rms'][mode]
    model.requires_grad_(False)
    adapters = {}
    for name, f in sorted(fs.items()):
        adapter = DetectorLinear(model.get_submodule(name), f, scales[name])
        parent, child = name.rsplit('.', 1)
        setattr(model.get_submodule(parent), child, adapter)
        adapters[name] = adapter
    return adapters


def train(mode):
    verify()
    if (OUT/f'fit_{mode}.json').exists():
        assert sha(OUT/f'weights_{mode}.pt') == read(OUT/f'fit_{mode}.json')['weights_sha256']
        return
    tc.seed_all()
    started = time.monotonic()
    model, tok, revision = tc.load_model()
    adapters = attach(model, mode)
    params = [a.output for a in adapters.values()]
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 645120
    encoded = tc.encode_training(tok, read(tc.DATA/'train.json'))
    dev = tc.encode_training(tok, read(tc.DATA/'dev_loss.json'))
    assert len(encoded) == 256 and len(dev) == 64
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    opt = torch.optim.Adam(params, lr=.001)
    initial = tc.completion_loss(model, dev)
    assert abs(initial-read(tc.OUT/'fit_svd.json')['history'][0]['dev_loss']) < 1e-5
    history = [{'epoch': 0, 'dev_loss': initial}]
    snapshots = [{name: a.output.detach().cpu().clone() for name, a in adapters.items()}]
    order, order_hashes = list(range(256)), []
    for epoch in (1, 2):
        random.Random(tc.SEED+epoch).shuffle(order)
        order_hashes.append(tc.digest(order))
        model.train()
        opt.zero_grad()
        losses = []
        for pos, idx in enumerate(order):
            loss = model(**encoded[idx], use_cache=False).loss
            assert torch.isfinite(loss)
            (loss/4*4096).backward()
            losses.append(float(loss.detach()))
            if (pos+1) % 4 == 0:
                for p in params:
                    assert p.grad is not None
                    p.grad.div_(4096)
                norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
                opt.step()
                with torch.no_grad():
                    for p in params:
                        p.mul_(torch.clamp(4/p.norm().clamp_min(1e-12), max=1.))
                opt.zero_grad()
            if (pos+1) % 32 == 0:
                print(f'{mode} epoch {epoch} [{pos+1}/256] NLL={np.mean(losses[-32:]):.4f} grad={float(norm):.4f}', flush=True)
        history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'dev_loss': tc.completion_loss(model, dev)})
        snapshots.append({name: a.output.detach().cpu().clone() for name, a in adapters.items()})
        tc.write_json(OUT/f'fit_{mode}_progress.json', history)
        print(mode, history[-1], flush=True)
    selected = min(history, key=lambda row: (row['dev_loss'], row['epoch']))
    torch.save(snapshots[selected['epoch']], OUT/f'weights_{mode}.pt')
    tc.write_json(OUT/f'fit_{mode}.json', {'mode': mode, 'created_at': now(), 'target_revision': revision,
        'development_lock_sha256': sha(OUT/'development_lock.json'), 'rms_sha256': sha(OUT/'gate_rms.json'),
        'weights_sha256': sha(OUT/f'weights_{mode}.pt'), 'trainable_parameters': 645120,
        'fixed_input_entries': 508928, 'seed': tc.SEED, 'lr': .001, 'loss_scale': 4096,
        'n_train': 256, 'n_dev': 64, 'epoch_order_sha256': order_hashes,
        'history': history, 'selected': selected, 'elapsed_seconds': time.monotonic()-started})


def merge(mode):
    verify()
    fit = read(OUT/f'fit_{mode}.json')
    assert fit['rms_sha256'] == sha(OUT/'gate_rms.json')
    assert fit['weights_sha256'] == sha(OUT/f'weights_{mode}.pt')
    if MERGED.exists():
        assert (MERGED/'owned_by_detector_transfer').exists(), 'Never remove an unowned checkpoint'
        shutil.rmtree(MERGED)
    MERGED.mkdir()
    (MERGED/'owned_by_detector_transfer').write_text('Regenerable from permanently saved compact factors.\n')
    model, tok, revision = tc.load_model()
    assert revision == fit['target_revision']
    adapters = attach(model, mode)
    weights = torch.load(OUT/f'weights_{mode}.pt', weights_only=True)
    with torch.no_grad():
        for name, a in adapters.items():
            a.output.copy_(weights[name])
    dev = tc.encode_training(tok, read(tc.DATA/'dev_loss.json'))
    adapter_nll = tc.completion_loss(model, dev)
    assert abs(adapter_nll-fit['selected']['dev_loss']) < 1e-5
    with torch.no_grad():
        for name, a in adapters.items():
            # Use the exact rounded forward output vector and input vector.
            delta = torch.outer((a.output*a.sigma).to(a.base.weight).float(), a.v.float())
            a.base.weight.add_(delta.to(a.base.weight))
            parent, child = name.rsplit('.', 1)
            setattr(model.get_submodule(parent), child, a.base)
    merged_nll = tc.completion_loss(model, dev)
    assert abs(merged_nll-adapter_nll) < .002, 'Material FP16 merge change'
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    model.save_pretrained(MERGED, safe_serialization=True)
    tok.save_pretrained(MERGED)
    state, checked = model.state_dict(), []
    for path in MERGED.glob('*.safetensors'):
        with safe_open(str(path), framework='pt', device='cpu') as sf:
            for key in sf.keys():
                assert torch.equal(sf.get_tensor(key), state[key].detach().cpu()), key
                checked.append(key)
    assert set(checked) == set(dict(model.named_parameters()))
    audit = {'mode': mode, 'fit_sha256': sha(OUT/f'fit_{mode}.json'),
        'adapter_dev_nll': adapter_nll, 'merged_dev_nll': merged_nll,
        'merge_nll_change': merged_nll-adapter_nll, 'saved_tensors_verified': len(checked),
        'saved_sha256': {p.name: sha(p) for p in MERGED.glob('*.safetensors')}}
    tc.write_json(OUT/f'merge_audit_{mode}.json', audit)
    tc.write_json(MERGED/'intervention.json', audit)


def evaluate(mode):
    verify()
    import vllm
    from transformers import AutoTokenizer
    audit = read(MERGED/'intervention.json')
    assert audit == read(OUT/f'merge_audit_{mode}.json') and audit['mode'] == mode
    for name, value in audit['saved_sha256'].items():
        assert sha(MERGED/name) == value
    problems = read(DATA/'development.json')
    directory = OUT/f'development_{mode}'
    directory.mkdir(exist_ok=True)
    manifest = {'mode': mode, 'n': 100, 'dataset_sha256': sha(DATA/'development.json'),
        'fit_sha256': sha(OUT/f'fit_{mode}.json'), 'merge_audit_sha256': sha(OUT/f'merge_audit_{mode}.json'),
        'backend': 'vllm_serial', 'vllm_version': vllm.__version__, 'dtype': 'float16', 'seed': tc.SEED,
        'max_new_tokens': 1024, 'batch_size': 1, 'max_num_seqs': 1, 'temperature': 0.,
        'repetition_penalty': 1.1, 'eos_token_ids': [151645, 151643], 'max_model_len': 3072}
    if (directory/'manifest.json').exists():
        assert read(directory/'manifest.json') == manifest
    tc.write_json(directory/'manifest.json', manifest)
    if (directory/'result.json').exists():
        return
    ip = directory/'items.jsonl'
    items = [json.loads(line) for line in ip.read_text().splitlines()] if ip.exists() else []
    assert [it['problem_id'] for it in items] == [p['problem_id'] for p in problems[:len(items)]]
    tok = AutoTokenizer.from_pretrained(MERGED)
    engine = vllm.LLM(model=str(MERGED), dtype='float16', max_model_len=3072, gpu_memory_utilization=.22,
        kv_cache_memory_bytes=256*1024**2, max_num_seqs=1, max_num_batched_tokens=3072,
        enable_prefix_caching=False, seed=tc.SEED, generation_config='vllm')
    sampling = vllm.SamplingParams(temperature=0., max_tokens=1024, repetition_penalty=1.1,
                                  stop_token_ids=[151645, 151643])
    with ip.open('a', buffering=1) as handle:
        for i in range(len(items), 100):
            p = problems[i]
            ids = tok(make_prompt(tok, p['problem']), truncation=True, max_length=2048)['input_ids']
            gen = engine.generate([{'prompt_token_ids': ids}], sampling, use_tqdm=False)[0].outputs[0]
            response = tok.decode(gen.token_ids, skip_special_tokens=True)
            pred = extract_boxed(response)
            item = {'idx': i, 'problem_id': p['problem_id'], 'gold': p['answer'], 'pred': pred,
                'correct': answers_match(pred, p['answer']), 'has_boxed': bool(pred), 'response': response,
                'generated_tokens': len(gen.token_ids), 'hit_token_limit': gen.finish_reason == 'length'}
            handle.write(json.dumps(item)+'\n')
            items.append(item)
            if (i+1) % 25 == 0:
                print(f'Development {mode}: {i+1}/100', flush=True)
    tc.write_json(directory/'result.json', result(items))


def result(items):
    correct = sum(it['correct'] for it in items)
    return {'correct': correct, 'total': len(items), 'accuracy': 100*correct/len(items),
        'wilson_ci': wilson_ci(correct, len(items)), 'items': items}


def analyze():
    verify()
    problems = read(DATA/'development.json')
    baseline = read(tc.OUT/'fresh_test_baseline_vllm/result.json')['items'][:100]
    results = {'baseline': result(baseline)}
    results.update({mode: read(OUT/f'development_{mode}/result.json') for mode in MODES})
    for mode, r in results.items():
        assert r['total'] == 100 and len(r['items']) == 100
        assert r['correct'] == sum(it['correct'] for it in r['items'])
        for p, it in zip(problems, r['items']):
            assert p['problem_id'] == it['problem_id'] and p['answer'] == it['gold']
            pred = extract_boxed(it['response'])
            assert pred == it['pred'] and answers_match(pred, it['gold']) == it['correct']
    advanced = results['svd']['correct']-results['baseline']['correct'] >= 5 and results['svd']['correct']-results['random']['correct'] >= 3
    summary = {'created_at': now(), 'status': 'development_only', 'passes_advance_rule': advanced,
        'results': {m: {k: v for k, v in r.items() if k != 'items'} for m, r in results.items()},
        'comparisons_descriptive_only': {f'svd_vs_{m}': paired(results[m], results['svd']) for m in ('baseline', 'random', 'math_basis')},
        'regraded_responses': 400, 'reserve_was_not_evaluated': True,
        'fit_sha256': {m: sha(OUT/f'fit_{m}.json') for m in MODES},
        'raw_response_sha256': {m: sha(OUT/f'development_{m}/items.jsonl') for m in MODES},
        'development_lock_sha256': sha(OUT/'development_lock.json')}
    tc.write_json(OUT/'development_decision.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'rms', 'train', 'merge', 'evaluate', 'analyze'])
    parser.add_argument('--mode', choices=MODES, default='svd')
    args = parser.parse_args()
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('Export HF_TOKEN before running scripts')
    torch.set_num_threads(2)
    if args.command in ('train', 'merge', 'evaluate'):
        globals()[args.command](args.mode)
    else:
        globals()[args.command]()

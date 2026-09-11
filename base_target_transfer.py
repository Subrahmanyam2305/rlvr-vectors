"""A separate, fixed-update general-base target development experiment."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

import transfer_calibration as tc
from detector_transfer import read, sha, now
from audit_source_training_overlap import normalize
from shared_eval import make_prompt, extract_boxed, answers_match, wilson_ci
from analyze_transfer_calibration import paired

ROOT = tc.ROOT
OUT = ROOT/'outputs/base_target_transfer'
DATA = ROOT/'data/base_target_transfer'
OVERLAY = OUT/'general_base_common_config'
MERGED = OUT/'disposable_merged'
MODES = ('baseline', 'svd', 'random', 'math_basis')
BASE_REV = '8faed761d45a263340a0528343f099c05c9a4323'
TARGET_REV = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'


def prepare():
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if (OUT/'development_lock.json').exists():
        verify()
        return
    original = read(tc.DATA/'manifest.json')
    development = tc.load_math500_split('val')
    for p in development:
        p['problem_id'] = tc.problem_id(p['problem'])
    excluded_rows = tc.load_math500_split('all') + read(ROOT/'data/detector_transfer/reserve_test.json')
    for split in ('train', 'dev_loss', 'fresh_test'):
        excluded_rows += read(tc.DATA/f'{split}.json')
    excluded = {tc.problem_id(p['problem']) for p in excluded_rows}
    norms = {hashlib.sha256(normalize(p['problem']).encode()).hexdigest() for p in excluded_rows}
    norms.update(read(tc.OUT/'source_training_overlap_audit.json')['source_normalized_hashes'])
    candidates = []
    info = HfApi().dataset_info(original['dataset'], revision=original['revision'])
    for filename in sorted(x.rfilename for x in info.siblings if '/test-' in x.rfilename and x.rfilename.endswith('.parquet')):
        path = hf_hub_download(original['dataset'], filename, repo_type='dataset', revision=original['revision'])
        for p in pd.read_parquet(path).to_dict('records'):
            key = tc.problem_id(p['problem'])
            norm = hashlib.sha256(normalize(p['problem']).encode()).hexdigest()
            answer = tc.reference_answer(p['solution'])
            if key in excluded or norm in norms or not answer:
                continue
            excluded.add(key)
            norms.add(norm)
            candidates.append({**p, 'answer': answer, 'problem_id': key, 'dataset_file': filename})
    candidates.sort(key=lambda p: tc.digest([20260912, p['problem_id']]))
    assert len(candidates) >= 1000
    tc.write_json(DATA/'development.json', development)
    tc.write_json(DATA/'reserve_test.json', candidates[:1000])
    tc.write_json(DATA/'manifest.json', {'dataset': original['dataset'], 'revision': original['revision'],
        'seed': 20260912, 'eligible_reserve': len(candidates), 'reserve_n': 1000, 'development_n': 50,
        'excludes_fixed_input_reserve': True, 'development_is_exposed': True})
    base = Path(snapshot_download('Qwen/Qwen2.5-1.5B', revision=BASE_REV, local_files_only=True,
                                  allow_patterns=['*.json', '*.safetensors', '*.txt']))
    target = Path(snapshot_download(tc.MODELS['target'], revision=TARGET_REV, local_files_only=True,
                                    allow_patterns=['*.json', '*.safetensors', '*.txt']))
    btokenizer, tokenizer = AutoTokenizer.from_pretrained(base), AutoTokenizer.from_pretrained(target)
    lengths = []
    for p in development+candidates[:1000]:
        a = btokenizer(make_prompt(btokenizer, p['problem']), add_special_tokens=False)['input_ids']
        b = tokenizer(make_prompt(tokenizer, p['problem']), add_special_tokens=False)['input_ids']
        assert a == b, 'Native prompt token IDs differ'
        lengths.append(len(a))
    assert max(lengths) <= 2048
    bcfg, tcfg = read(base/'config.json'), read(target/'config.json')
    differences = {k: {'base': bcfg.get(k), 'common_target': tcfg.get(k)}
                   for k in sorted(set(bcfg)|set(tcfg)) if bcfg.get(k) != tcfg.get(k)}
    OVERLAY.mkdir(exist_ok=True)
    for p in base.glob('*.safetensors*'):
        dest = OVERLAY/p.name
        if not dest.exists(): dest.symlink_to(p.resolve())
    for name in ('config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
                 'special_tokens_map.json', 'vocab.json', 'merges.txt', 'chat_template.jinja'):
        p = target/name
        if p.exists() and not (OVERLAY/name).exists(): (OVERLAY/name).symlink_to(p.resolve())
    assert list(OVERLAY.glob('*.safetensors'))
    tc.write_json(OUT/'configuration_audit.json', {'base_weight_revision': BASE_REV,
        'common_configuration_revision': TARGET_REV, 'native_configuration_differences': differences,
        'native_prompt_token_ids_identical': True, 'n_prompts_verified': len(lengths),
        'maximum_prompt_tokens': max(lengths), 'overlay_files_sha256': {p.name: sha(p) for p in OVERLAY.iterdir()}})
    files = [ROOT/n for n in ('base_target_transfer.py', 'base_target_protocol.md', 'test_base_target_transfer.py',
             'run_base_target_development.sh', 'detector_transfer.py', 'transfer_calibration.py', 'shared_eval.py',
             'analyze_transfer_calibration.py', 'audit_source_training_overlap.py')]
    files += [DATA/f'{s}.json' for s in ('development', 'reserve_test', 'manifest')]
    files += [tc.OUT/n for n in ('rank1_factors.pt', 'math_basis_factors.pt', 'source_training_overlap_audit.json')]
    files += [OUT/'configuration_audit.json', ROOT/'data/detector_transfer/reserve_test.json', tc.DATA/'dev_loss.json']
    tc.write_json(OUT/'development_lock.json', {'created_at': now(),
        'known_outcomes': 'Original Instruct MATH confirmation negative; fixed-input development and original GSM8K outcomes uninspected',
        'sha256': {str(p.relative_to(ROOT)): sha(p) for p in files},
        'advance_rule': {'overall_vs_baseline': 5, 'overall_vs_random': 3, 'within_baseline_boxed_vs_baseline': 2},
        'joint_family': 'Original six plus six fixed-input contrasts if advanced plus four base-target contrasts if advanced'})
    print('General-base target, development and separate fresh reserve locked', flush=True)


def verify():
    for name, value in read(OUT/'development_lock.json')['sha256'].items():
        assert sha(ROOT/name) == value, name


def verify_model(path):
    for name, value in read(OUT/'configuration_audit.json')['overlay_files_sha256'].items():
        assert sha(OVERLAY/name) == value, name
    if path == MERGED:
        audit = read(MERGED/'intervention.json')
        for name, value in audit['saved_sha256'].items():
            assert sha(MERGED/name) == value


def merge(mode):
    verify()
    verify_model(OVERLAY)
    if mode != 'baseline':
        if MERGED.exists():
            assert (MERGED/'owned_by_base_target_transfer').exists()
            shutil.rmtree(MERGED)
        MERGED.mkdir()
        (MERGED/'owned_by_base_target_transfer').write_text('Regenerable from frozen source factors and base weights.\n')
    model = AutoModelForCausalLM.from_pretrained(OVERLAY, torch_dtype=torch.float16,
                                                attn_implementation='sdpa').to('cuda')
    model.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(OVERLAY)
    tok.pad_token = tok.eos_token
    dev = tc.encode_training(tok, read(tc.DATA/'dev_loss.json'))
    baseline_nll = tc.completion_loss(model, dev)
    audit = {'mode': mode, 'base_weight_revision': BASE_REV, 'common_configuration_revision': TARGET_REV,
             'development_lock_sha256': sha(OUT/'development_lock.json'), 'target_trained_parameters': 0,
             'coefficient': 0 if mode == 'baseline' else 1, 'baseline_dev_nll': baseline_nll}
    if mode == 'baseline':
        tc.write_json(OUT/'merge_audit_baseline.json', audit)
        return
    assert abs(baseline_nll-read(OUT/'merge_audit_baseline.json')['baseline_dev_nll']) < 1e-5
    fs = torch.load(tc.OUT/('math_basis_factors.pt' if mode == 'math_basis' else 'rank1_factors.pt'), weights_only=True)
    adapters, generator = {}, torch.Generator().manual_seed(tc.SEED)
    for name, f in sorted(fs.items()):
        a = tc.CalibratedLinear(model.get_submodule(name), f, mode == 'random', generator)
        a.coefficient.requires_grad_(False)
        a.coefficient.fill_(1.)
        parent, child = name.rsplit('.', 1)
        setattr(model.get_submodule(parent), child, a)
        adapters[name] = a
    assert len(adapters) == 196 and not any(p.requires_grad for p in model.parameters())
    adapter_nll = tc.completion_loss(model, dev)
    tc.merge_adapters(model, adapters)
    merged_nll = tc.completion_loss(model, dev)
    assert abs(adapter_nll-merged_nll) < .002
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
    audit.update({'adapter_dev_nll': adapter_nll, 'merged_dev_nll': merged_nll,
        'merge_nll_change': merged_nll-adapter_nll, 'saved_tensors_verified': len(checked),
        'saved_sha256': {p.name: sha(p) for p in MERGED.glob('*.safetensors')}})
    tc.write_json(OUT/f'merge_audit_{mode}.json', audit)
    tc.write_json(MERGED/'intervention.json', audit)


def result(items):
    correct = sum(it['correct'] for it in items)
    return {'correct': correct, 'total': len(items), 'accuracy': 100*correct/len(items) if items else None,
        'wilson_ci': wilson_ci(correct, len(items)) if items else None, 'items': items}


def baseline_boxed(results):
    mask = [it['has_boxed'] for it in results['baseline']['items']]
    return {m: result([it for it, keep in zip(r['items'], mask) if keep]) for m, r in results.items()}


def advance(results):
    subset = baseline_boxed(results)
    return (results['svd']['correct']-results['baseline']['correct'] >= 5
            and results['svd']['correct']-results['random']['correct'] >= 3
            and subset['svd']['correct']-subset['baseline']['correct'] >= 2)


def evaluate(mode):
    verify()
    import vllm
    path = OVERLAY if mode == 'baseline' else MERGED
    verify_model(path)
    audit = read(OUT/f'merge_audit_{mode}.json')
    if mode != 'baseline': assert read(MERGED/'intervention.json') == audit
    problems = read(DATA/'development.json')
    directory = OUT/f'development_{mode}'
    directory.mkdir(exist_ok=True)
    manifest = {'mode': mode, 'n': 50, 'development_lock_sha256': sha(OUT/'development_lock.json'),
        'dataset_sha256': sha(DATA/'development.json'), 'merge_audit_sha256': sha(OUT/f'merge_audit_{mode}.json'),
        'backend': 'vllm_serial', 'vllm_version': vllm.__version__, 'dtype': 'float16', 'seed': tc.SEED,
        'max_new_tokens': 1024, 'batch_size': 1, 'max_num_seqs': 1, 'temperature': 0.,
        'repetition_penalty': 1.1, 'eos_token_ids': [151645, 151643], 'max_model_len': 3072}
    if (directory/'manifest.json').exists(): assert read(directory/'manifest.json') == manifest
    tc.write_json(directory/'manifest.json', manifest)
    if (directory/'result.json').exists(): return
    ip = directory/'items.jsonl'
    items = [json.loads(line) for line in ip.read_text().splitlines()] if ip.exists() else []
    assert [it['problem_id'] for it in items] == [p['problem_id'] for p in problems[:len(items)]]
    tok = AutoTokenizer.from_pretrained(path)
    engine = vllm.LLM(model=str(path), dtype='float16', max_model_len=3072, gpu_memory_utilization=.22,
        kv_cache_memory_bytes=256*1024**2, max_num_seqs=1, max_num_batched_tokens=3072,
        enable_prefix_caching=False, seed=tc.SEED, generation_config='vllm')
    sampling = vllm.SamplingParams(temperature=0., max_tokens=1024, repetition_penalty=1.1,
                                  stop_token_ids=[151645,151643])
    with ip.open('a', buffering=1) as handle:
        for i in range(len(items), len(problems)):
            p = problems[i]
            ids = tok(make_prompt(tok, p['problem']), truncation=True, max_length=2048)['input_ids']
            gen = engine.generate([{'prompt_token_ids': ids}], sampling, use_tqdm=False)[0].outputs[0]
            response = tok.decode(gen.token_ids, skip_special_tokens=True)
            pred = extract_boxed(response)
            item = {'idx': i, 'problem_id': p['problem_id'], 'gold': p['answer'], 'pred': pred,
                'correct': answers_match(pred,p['answer']), 'has_boxed': bool(pred), 'response': response,
                'generated_tokens': len(gen.token_ids), 'hit_token_limit': gen.finish_reason == 'length'}
            handle.write(json.dumps(item)+'\n')
            items.append(item)
            if (i+1)%10 == 0: print(f'Base-target development {mode}: {i+1}/50', flush=True)
    tc.write_json(directory/'result.json', result(items))


def analyze():
    verify()
    data = read(DATA/'development.json')
    results = {m: read(OUT/f'development_{m}/result.json') for m in MODES}
    for mode, r in results.items():
        assert r['total'] == len(r['items']) == 50
        assert r['items'] == [json.loads(line) for line in (OUT/f'development_{mode}/items.jsonl').read_text().splitlines()]
        assert r['correct'] == sum(it['correct'] for it in r['items'])
        for p, it in zip(data, r['items']):
            assert p['problem_id'] == it['problem_id'] and p['answer'] == it['gold']
            pred = extract_boxed(it['response'])
            assert pred == it['pred'] and bool(pred) == it['has_boxed']
            assert answers_match(pred,it['gold']) == it['correct']
    subset = baseline_boxed(results)
    strip = lambda r: {k:v for k,v in r.items() if k!='items'}
    summary = {'created_at': now(), 'status': 'development_only', 'passes_advance_rule': advance(results),
        'results': {m:strip(r) for m,r in results.items()},
        'baseline_boxed_subset': {m:strip(r) for m,r in subset.items()},
        'generation_diagnostics': {m:{'boxed_rate':sum(it['has_boxed'] for it in r['items'])/50,
             'token_limit_rate':sum(it['hit_token_limit'] for it in r['items'])/50,
             'mean_generated_tokens':sum(it['generated_tokens'] for it in r['items'])/50} for m,r in results.items()},
        'comparisons_descriptive_only': {f'svd_vs_{m}':paired(results[m],results['svd']) for m in ('baseline','random','math_basis')},
        'regraded_responses':200, 'reserve_was_not_evaluated':True,
        'raw_sha256':{m:sha(OUT/f'development_{m}/items.jsonl') for m in MODES},
        'development_lock_sha256':sha(OUT/'development_lock.json')}
    if subset['baseline']['total']:
        summary['baseline_boxed_comparison_descriptive_only'] = paired(subset['baseline'],subset['svd'])
    tc.write_json(OUT/'development_decision.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare','merge','evaluate','analyze'])
    parser.add_argument('--mode', choices=MODES, default='baseline')
    args = parser.parse_args()
    if not os.environ.get('HF_TOKEN'): raise RuntimeError('Export HF_TOKEN before running scripts')
    torch.set_num_threads(2)
    if args.command in ('merge','evaluate'): globals()[args.command](args.mode)
    else: globals()[args.command]()

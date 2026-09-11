"""Conditional fresh MATH confirmation for the two already specified candidates."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from safetensors import safe_open

import transfer_calibration as tc
import base_target_transfer as bt
import teacher_trace_calibration as tt
from detector_transfer import read, sha
from analyze_transfer_calibration import paired
from shared_eval import make_prompt, extract_boxed, answers_match

STUDIES = ('base_target_transfer', 'teacher_trace_calibration')
MODES = ('baseline', 'svd', 'random', 'math_basis')
GENERATION = {'n': 1000, 'dtype': 'float16', 'batch_size': 1, 'max_num_seqs': 1,
              'max_new_tokens': 1024, 'max_model_len': 3072, 'temperature': 0.,
              'repetition_penalty': 1.1, 'eos_token_ids': [151645, 151643],
              'seed': tc.SEED, 'enable_prefix_caching': False, 'kv_cache_memory_bytes': 256*1024**2}


def verify_analysis_plan():
    for name, value in read(tc.ROOT/'outputs/followup_analysis_plan.json')['sha256'].items():
        assert sha(tc.ROOT/name) == value, name


def paths(study):
    module = bt if study == 'base_target_transfer' else tt
    return module, module.OUT/'confirmation', module.OUT/'confirmation_disposable_merged'


def gate(study):
    module, _, _ = paths(study)
    decision = read(module.OUT/'development_decision.json')
    if not decision['passes_advance_rule']:
        return False
    assert decision['status'] == 'development_only'
    r, s = decision['results'], decision['baseline_boxed_subset']
    assert r['svd']['correct']-r['baseline']['correct'] >= 5
    assert r['svd']['correct']-r['random']['correct'] >= 3
    assert s['svd']['correct']-s['baseline']['correct'] >= 2
    module.verify()
    if module is tt:
        module.lock_selected()
    return True


def baseline_path(study):
    return bt.OVERLAY if study == 'base_target_transfer' else tt.model_path('target')


def prepare(study):
    verify_analysis_plan()
    assert gate(study), 'Failed development candidates cannot access a fresh reserve'
    module, out, _ = paths(study)
    out.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(baseline_path(study))
    data = read(module.DATA/'reserve_test.json')
    assert len(data) == 1000 and len({p['problem_id'] for p in data}) == 1000
    lengths = [len(tok(make_prompt(tok, p['problem']), add_special_tokens=False)['input_ids']) for p in data]
    assert max(lengths) <= 2048
    files = [Path(__file__), tc.ROOT/'run_followup_confirmation.sh',
             module.OUT/'development_lock.json', module.OUT/'development_decision.json',
             module.DATA/'reserve_test.json', tc.OUT/'rank1_factors.pt', tc.OUT/'math_basis_factors.pt',
             tc.ROOT/'base_target_transfer.py', tc.ROOT/'teacher_trace_calibration.py',
             tc.ROOT/'shared_eval.py', tc.ROOT/'analyze_transfer_calibration.py']
    if module is tt:
        files.append(module.OUT/'selected_fits_lock.json')
    else:
        files.append(module.OUT/'configuration_audit.json')
    files += [module.OUT/f'merge_audit_{m}.json' for m in MODES if m != 'baseline']
    cfg = {'study': study, 'generation': GENERATION, 'maximum_prompt_tokens': max(lengths),
           'primary_comparisons': ['svd_vs_baseline', 'svd_vs_random', 'svd_vs_math_basis', 'svd_vs_baseline_boxed'],
           'family': 'Original six plus four for each advanced follow-up; final joint Holm only.',
           'sha256': {str(p.relative_to(tc.ROOT)): sha(p) for p in files}}
    lock = out/'execution_lock.json'
    if lock.exists():
        assert read(lock)['configuration'] == cfg
    else:
        tc.write_json(lock, {'created_at': datetime.now(timezone.utc).isoformat(), 'configuration': cfg})


def verify(study):
    module, out, _ = paths(study)
    assert gate(study)
    cfg = read(out/'execution_lock.json')['configuration']
    assert cfg['generation'] == GENERATION
    for name, value in cfg['sha256'].items():
        assert sha(tc.ROOT/name) == value, name
    return module, out


def merge(study, mode):
    module, out = verify(study)
    _, _, merged = paths(study)
    if mode == 'baseline':
        native = baseline_path(study)
        expected = (read(bt.OUT/'configuration_audit.json')['overlay_files_sha256'] if module is bt else
                    read(tt.OUT/'model_input_audit.json')['models']['target']['files_sha256'])
        for name, value in expected.items():
            assert sha(native/name) == value, name
        tc.write_json(out/'merge_audit_baseline.json', {'mode': mode, 'files_sha256': expected})
        return
    expected = read(module.OUT/f'merge_audit_{mode}.json')['saved_sha256']
    if merged.exists():
        assert (merged/'owned_by_followup_confirmation').is_file()
        shutil.rmtree(merged)
    merged.mkdir()
    (merged/'owned_by_followup_confirmation').write_text('Regenerable from frozen development intervention.\n')
    # CPU reconstruction is accepted only if its serialized weights are bitwise
    # identical to the already audited GPU-merged development checkpoint.
    model = AutoModelForCausalLM.from_pretrained(baseline_path(study), torch_dtype=torch.float16,
                                                attn_implementation='sdpa').eval()
    tok = AutoTokenizer.from_pretrained(baseline_path(study))
    tok.pad_token = tok.eos_token
    adapters = tt.attach(model, mode)
    selected = 1. if module is bt else read(module.OUT/f'fit_{mode}.json')['selected']['coefficients']
    tc.set_coefficients(adapters, selected)
    tc.merge_adapters(model, adapters)
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    model.save_pretrained(merged, safe_serialization=True)
    tok.save_pretrained(merged)
    saved = {p.name: sha(p) for p in merged.glob('*.safetensors')}
    assert saved == expected, 'Fresh reconstruction must match the frozen development weights exactly'
    state, checked = model.state_dict(), []
    for path in merged.glob('*.safetensors'):
        with safe_open(str(path), framework='pt', device='cpu') as sf:
            for name in sf.keys():
                assert torch.equal(sf.get_tensor(name), state[name].detach().cpu()), name
                checked.append(name)
    assert set(checked) == set(dict(model.named_parameters()))
    audit = {'mode': mode, 'saved_tensors_verified': len(checked),
             'development_weight_identity_verified': True, 'files_sha256': saved,
             'development_merge_audit_sha256': sha(module.OUT/f'merge_audit_{mode}.json')}
    tc.write_json(out/f'merge_audit_{mode}.json', audit)
    tc.write_json(merged/'intervention.json', audit)


def evaluate(study, mode):
    module, out = verify(study)
    import vllm
    _, _, merged = paths(study)
    model_path = baseline_path(study) if mode == 'baseline' else merged
    audit = read(out/f'merge_audit_{mode}.json')
    if mode != 'baseline':
        assert read(merged/'intervention.json') == audit
    for name, value in audit['files_sha256'].items():
        assert sha(model_path/name) == value, name
    data = read(module.DATA/'reserve_test.json')
    directory = out/mode
    directory.mkdir(exist_ok=True)
    manifest = {'study': study, 'mode': mode, **GENERATION,
                'vllm_version': vllm.__version__, 'execution_lock_sha256': sha(out/'execution_lock.json'),
                'merge_audit_sha256': sha(out/f'merge_audit_{mode}.json')}
    mp = directory/'manifest.json'
    if mp.exists():
        assert read(mp) == manifest
    else:
        tc.write_json(mp, manifest)
    if (directory/'result.json').exists():
        return
    raw = directory/'items.jsonl'
    items = [json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
    assert [it['problem_id'] for it in items] == [p['problem_id'] for p in data[:len(items)]]
    tok = AutoTokenizer.from_pretrained(model_path)
    engine = vllm.LLM(model=str(model_path), dtype='float16', max_model_len=3072,
        gpu_memory_utilization=.22, kv_cache_memory_bytes=256*1024**2, max_num_seqs=1,
        max_num_batched_tokens=3072, enable_prefix_caching=False, seed=tc.SEED, generation_config='vllm')
    sampling = vllm.SamplingParams(temperature=0., max_tokens=1024, repetition_penalty=1.1,
                                   stop_token_ids=[151645, 151643])
    with raw.open('a', buffering=1) as handle:
        for i in range(len(items), 1000):
            p = data[i]
            ids = tok(make_prompt(tok, p['problem']), add_special_tokens=False)['input_ids']
            assert len(ids) <= 2048
            generation = engine.generate([{'prompt_token_ids': ids}], sampling, use_tqdm=False)[0].outputs[0]
            response = tok.decode(generation.token_ids, skip_special_tokens=True)
            pred = extract_boxed(response)
            row = {'idx': i, 'problem_id': p['problem_id'], 'gold': p['answer'], 'pred': pred,
                   'correct': answers_match(pred, p['answer']), 'has_boxed': bool(pred), 'response': response,
                   'generated_tokens': len(generation.token_ids), 'hit_token_limit': generation.finish_reason == 'length'}
            handle.write(json.dumps(row)+'\n')
            items.append(row)
            if (i+1) % 50 == 0:
                print(f'{study} fresh {mode}: {i+1}/1000', flush=True)
    tc.write_json(directory/'result.json', bt.result(items))


def analyze(study):
    module, out = verify(study)
    data = read(module.DATA/'reserve_test.json')
    results = {m: read(out/m/'result.json') for m in MODES}
    raw_hashes = {}
    for mode, r in results.items():
        raw = out/mode/'items.jsonl'
        assert r['items'] == [json.loads(line) for line in raw.read_text().splitlines()]
        assert r['total'] == len(r['items']) == 1000
        assert r['correct'] == sum(it['correct'] for it in r['items'])
        assert read(out/mode/'manifest.json')['execution_lock_sha256'] == sha(out/'execution_lock.json')
        for i, (p, it) in enumerate(zip(data, r['items'])):
            assert it['idx'] == i and it['problem_id'] == p['problem_id'] and it['gold'] == p['answer']
            assert it['pred'] == extract_boxed(it['response']) and it['has_boxed'] == bool(it['pred'])
            assert it['correct'] == answers_match(it['pred'], it['gold'])
        raw_hashes[mode] = sha(raw)
    subset = bt.baseline_boxed(results)
    contrasts = {f'svd_vs_{m}': paired(results[m], results['svd']) for m in MODES if m != 'svd'}
    if subset['baseline']['total']:
        contrasts['svd_vs_baseline_boxed'] = paired(subset['baseline'], subset['svd'])
    else:
        contrasts['svd_vs_baseline_boxed'] = {'p_value': 1., 'mean_diff_pp': None,
            'ci_low_pp': None, 'ci_high_pp': None, 'lost': 0, 'gained': 0, 'not_estimable': True}
    strip = lambda r: {k: v for k, v in r.items() if k != 'items'}
    summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'study': study,
        'status': 'completed_followup_confirmation', 'n': 1000, 'regraded_responses': 4000,
        'results': {m: strip(r) for m, r in results.items()},
        'baseline_boxed_subset': {m: strip(r) for m, r in subset.items()},
        'comparisons': contrasts, 'multiplicity': 'Unadjusted here; requires final joint Holm family.',
        'generation_diagnostics': {m: {'boxed_rate': sum(it['has_boxed'] for it in r['items'])/1000,
            'token_limit_rate': sum(it['hit_token_limit'] for it in r['items'])/1000,
            'mean_generated_tokens': sum(it['generated_tokens'] for it in r['items'])/1000} for m, r in results.items()},
        'raw_sha256': raw_hashes, 'execution_lock_sha256': sha(out/'execution_lock.json')}
    tc.write_json(out/'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['gate', 'prepare', 'merge', 'evaluate', 'analyze'])
    p.add_argument('--study', choices=STUDIES, required=True)
    p.add_argument('--mode', choices=MODES, default='baseline')
    args = p.parse_args()
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('Export HF_TOKEN before running scripts')
    torch.set_num_threads(2)
    if args.command == 'gate':
        raise SystemExit(0 if gate(args.study) else 2)
    if args.command in ('merge', 'evaluate'):
        globals()[args.command](args.study, args.mode)
    else:
        globals()[args.command](args.study)

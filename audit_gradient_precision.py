"""Post-confirmation numerical check; never fits parameters or reads test scores."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path

import torch

import transfer_calibration as tc
import learned_basis_control as lc

OUT = tc.OUT/'gradient_precision'
SCALES = (1024, 4096)


def measure(model, adapters, encoded, scale):
    model.eval()
    model.zero_grad(set_to_none=True)
    losses = []
    for item in encoded:
        loss = model(**item, use_cache=False).loss
        assert torch.isfinite(loss)
        losses.append(float(loss.detach()))
        (loss/len(encoded)*scale).backward()
    gradient = {}
    for name, adapter in adapters.items():
        assert adapter.coefficient.grad is not None
        value = float(adapter.coefficient.grad)/scale
        assert math.isfinite(value)
        gradient[name] = value
    model.zero_grad(set_to_none=True)
    return {'nll': sum(losses)/len(losses), 'scalar_gradient': gradient}


def plan():
    OUT.mkdir(exist_ok=True)
    paths = [Path(__file__), tc.ROOT/'test_gradient_precision.py',
             tc.ROOT/'run_gradient_precision_audit.sh', tc.ROOT/'transfer_calibration.py',
             tc.ROOT/'learned_basis_control.py', tc.DATA/'dev_loss.json',
             tc.OUT/'rank1_factors.pt', tc.OUT/'math_basis_factors.pt']
    cfg = {'scales': list(SCALES), 'n_dev': 64, 'parameter_updates': 0,
           'modes': ['svd', 'random', 'math_basis'],
           'configuration': 'Same FP16 model/adapter, no gradient checkpointing; scale loss, unscale FP32 scalar gradients.',
           'known_outcomes': 'Original MATH and fixed-input development failures; GSM8K/base-target outcomes uninspected.',
           'sha256': {str(p.relative_to(tc.ROOT)): lc.sha(p) for p in paths}}
    p = OUT/'plan.json'
    if p.exists():
        assert lc.read(p)['configuration'] == cfg
    else:
        tc.write_json(p, {'created_at': datetime.now(timezone.utc).isoformat(), 'configuration': cfg})


def run():
    plan()
    lc.verify_lock()
    model, tok, revision = tc.load_model()
    assert revision == '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
    torch.set_num_threads(2)
    encoded = tc.encode_training(tok, lc.read(tc.DATA/'dev_loss.json'))
    assert len(encoded) == 64
    results = {}
    for mode in ('svd', 'random', 'math_basis'):
        adapters = lc.attach_control(model) if mode == 'math_basis' else tc.attach(model, mode == 'random')
        assert len(adapters) == 196 and all(float(a.coefficient) == 0 for a in adapters.values())
        basis_norm = {name: a.sigma*float(a.u.float().norm())*float(a.v.float().norm())
                      for name, a in adapters.items()}
        results[mode] = {}
        for scale in SCALES:
            measured = measure(model, adapters, encoded, scale)
            projected = {name: value/basis_norm[name] for name, value in measured['scalar_gradient'].items()}
            measured['unit_frobenius_per_projection_gradient'] = projected
            measured['unit_frobenius_projected_gradient_norm'] = math.sqrt(sum(v*v for v in projected.values()))
            measured['zero_scalar_gradients'] = sum(v == 0 for v in measured['scalar_gradient'].values())
            results[mode][str(scale)] = measured
            tc.write_json(OUT/'progress.json', results)
            print(mode, scale, measured['unit_frobenius_projected_gradient_norm'], flush=True)
        for name, a in adapters.items():
            assert float(a.coefficient) == 0
            parent, child = name.rsplit('.', 1)
            setattr(model.get_submodule(parent), child, a.base)
    baseline = lc.read(tc.OUT/'fit_svd.json')['history'][0]['dev_loss']
    assert all(abs(r['nll']-baseline) < 1e-5 for per_mode in results.values() for r in per_mode.values())
    comparison = {}
    original = lc.read(tc.OUT/'calibration_numerics_audit.json')
    original_math = lc.read(tc.OUT/'math_basis_numerics_audit.json')
    for mode, measured in results.items():
        a = measured['1024']['unit_frobenius_per_projection_gradient']
        b = measured['4096']['unit_frobenius_per_projection_gradient']
        ref = original_math['initial_gradient'] if mode == 'math_basis' else original[mode]['initial_gradient']
        old = ref['unit_frobenius_per_projection_gradient']
        norm = math.sqrt(sum(v*v for v in b.values()))
        comparison[mode] = {
            'relative_vector_difference_1024_vs_4096': math.sqrt(sum((a[n]-b[n])**2 for n in b))/norm,
            'relative_vector_difference_original_unscaled_vs_4096': math.sqrt(sum((old[n]-b[n])**2 for n in b))/norm,
            'original_unscaled_projected_norm': ref['unit_frobenius_projected_gradient_norm'],
            'scaled_4096_projected_norm': norm}
    ratio = {str(scale): results['svd'][str(scale)]['unit_frobenius_projected_gradient_norm']/results['random'][str(scale)]['unit_frobenius_projected_gradient_norm'] for scale in SCALES}
    summary = {'created_at': datetime.now(timezone.utc).isoformat(), 'plan_sha256': lc.sha(OUT/'plan.json'),
               'scope': 'Post-confirmation development-only numerical sensitivity audit; no fitting or test outcome access.',
               'results': results, 'comparisons': comparison, 'svd_to_random_projected_norm_ratio': ratio}
    tc.write_json(OUT/'audit.json', summary)
    print(json.dumps({'comparisons': comparison, 'ratios': ratio}, indent=2), flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('command', choices=['plan', 'run'])
    args = p.parse_args()
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('Export HF_TOKEN before running scripts')
    globals()[args.command]()

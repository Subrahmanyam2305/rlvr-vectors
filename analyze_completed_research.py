"""Joint inference after every committed development decision and fresh run."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from analyze_transfer_calibration import holm
from detector_transfer import read, sha
import transfer_calibration as tc
from followup_confirmation import verify_analysis_plan

STUDIES = ('base_target_transfer', 'teacher_trace_calibration')
CONTRASTS = ('svd_vs_baseline', 'svd_vs_random', 'svd_vs_math_basis', 'svd_vs_baseline_boxed')


def main():
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('Export HF_TOKEN before running scripts')
    verify_analysis_plan()
    # This ordering enforces the remaining original-GSM8K blinding commitment.
    decisions = {s: read(tc.ROOT/f'outputs/{s}/development_decision.json') for s in STUDIES}
    assert not read(tc.ROOT/'outputs/detector_transfer/development_decision.json')['passes_advance_rule']
    original_path = tc.OUT/'summary_learned_control.json'
    original = read(original_path)
    assert original['status'] == 'completed_learned_basis_control_study'
    assert len(original['comparisons']) == 6
    comparisons = {k: {**r, 'scope': 'original prospective study'} for k, r in original['comparisons'].items()}
    sources = {str(original_path.relative_to(tc.ROOT)): sha(original_path)}
    fresh, unused = {}, []
    for study, decision in decisions.items():
        dp = tc.ROOT/f'outputs/{study}/development_decision.json'
        sources[str(dp.relative_to(tc.ROOT))] = sha(dp)
        out = tc.ROOT/f'outputs/{study}/confirmation'
        if not decision['passes_advance_rule']:
            assert not list(out.glob('*/items.jsonl')), 'A failed candidate must not consume its reserve'
            unused += [f'{study}_{c}' for c in CONTRASTS]
            continue
        path = out/'summary.json'
        result = read(path)
        assert result['status'] == 'completed_followup_confirmation'
        assert result['n'] == 1000 and result['regraded_responses'] == 4000
        assert set(result['comparisons']) == set(CONTRASTS)
        fresh[study] = result
        sources[str(path.relative_to(tc.ROOT))] = sha(path)
        comparisons.update({f'{study}_{c}': {**r, 'scope': study} for c, r in result['comparisons'].items()})
    pvalues = {k: r['p_value'] for k, r in comparisons.items()}
    assert len(pvalues) in (6, 10, 14)
    executed = holm(pvalues)
    # Extra sensitivity check: reserve all 14 potential hypothesis slots, even
    # when development gates prevent testing some of them. Preserve the planned
    # executed-family result and label this stronger adjustment separately.
    maximum = holm({**pvalues, **{k: 1. for k in unused}})
    assert len(maximum) == 14
    for key, r in comparisons.items():
        r['joint_executed_family_holm_p'] = executed[key]
        r['maximum_14_slot_holm_p'] = maximum[key]
        positive = r['mean_diff_pp'] is not None and r['mean_diff_pp'] > 0
        r['positive_significant_executed_family'] = positive and executed[key] < .05
        r['positive_significant_maximum_family'] = positive and maximum[key] < .05
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'status': 'all_committed_comparisons_complete',
        'executed_family_size': len(pvalues), 'maximum_family_size': 14,
        'maximum_family_scope': 'Additional sensitivity check, padding unexecuted fresh contrasts with p=1.',
        'comparisons': comparisons, 'unexecuted_slots': unused,
        'original_study': original, 'fresh_followups': fresh,
        'development_decisions': decisions, 'source_summary_sha256': sources}
    path = tc.ROOT/'outputs/completed_research_summary.json'
    tc.write_json(path, result)
    print(json.dumps({k: result[k] for k in ('status', 'executed_family_size', 'maximum_family_size', 'comparisons')}, indent=2))


if __name__ == '__main__':
    main()

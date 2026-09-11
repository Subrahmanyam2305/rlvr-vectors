"""Verify completed research provenance and inference without changing outcomes."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from scipy.stats import binomtest

import base_target_transfer as bt
import detector_transfer as dt
import followup_confirmation as fc
import gsm8k_replication as gr
import learned_basis_control as lc
import transfer_calibration as tc

ROOT, OUT = tc.ROOT, tc.OUT
checked = {}


def check_hash(path, expected):
    actual = lc.sha(path)
    assert actual == expected, str(path)
    checked[str(path.relative_to(ROOT))] = actual


def check_artifacts(audit, prefix):
    assert audit['passed']
    for mode, files in audit['artifact_sha256'].items():
        for name, expected in files.items():
            check_hash(OUT/f'{prefix}_{mode}_vllm'/name, expected)


def adjusted(values):
    """Independent, monotone Holm calculation for checking stored results."""
    result, maximum = {}, 0.
    for index, (key, value) in enumerate(sorted(values.items(), key=lambda kv: kv[1])):
        maximum = max(maximum, (len(values)-index)*value)
        result[key] = min(1., maximum)
    return result


def main():
    assert os.environ.get('HF_TOKEN'), 'Export HF_TOKEN before running scripts'
    fc.verify_analysis_plan()
    fc.verify('teacher_trace_calibration')
    dt.verify()
    bt.verify()
    lc.verify_lock()
    gr.verify_lock()

    joint_path = ROOT/'outputs/completed_research_summary.json'
    joint = lc.read(joint_path)
    assert joint['status'] == 'all_committed_comparisons_complete'
    assert joint['executed_family_size'] == len(joint['comparisons']) == 10
    assert joint['maximum_family_size'] == 14
    for name, value in joint['source_summary_sha256'].items():
        check_hash(ROOT/name, value)

    original = joint['original_study']
    math_audit = lc.read(OUT/'confirmation_audit.json')
    check_artifacts(math_audit, 'fresh_test')
    check_hash(OUT/'summary_fresh_test_vllm.json', math_audit['summary_sha256'])
    gsm_audit = original['benchmarks']['gsm8k']['audit']
    check_artifacts(gsm_audit, 'gsm8k')
    learned = original['learned_control_audit']
    assert learned['passed']
    for split, files in learned['artifact_sha256'].items():
        for name, value in files.items():
            check_hash(OUT/f'{split}_math_basis_vllm'/name, value)
    check_hash(OUT/'summary_two_benchmark.json', learned['original_study_sha256'])
    check_hash(lc.LOCK, learned['execution_lock_sha256'])
    original_regrades = math_audit['n_responses_regraded'] + gsm_audit['n_responses_regraded'] + learned['n_responses_regraded']
    assert original_regrades == 10276

    lock = lc.read(OUT/'confirmation_lock.json')['configuration']
    expected = {
        tc.DATA/'fresh_test.json': lock['fresh_data_sha256'],
        tc.DATA/'manifest.json': lock['data_manifest_sha256'],
        OUT/'rank1_factors.pt': lock['factor_sha256'],
        OUT/'checkpoint_factor_audit.json': lock['checkpoint_factor_audit_sha256'],
        ROOT/'outputs/flashinfer_python310_compat.patch': lock['environment_patch_sha256'],
        **{ROOT/name: value for name, value in lock['code_sha256'].items()},
        **{OUT/f'fit_{mode}.json': value for mode, value in lock['fit_sha256'].items()},
    }
    for path, value in expected.items():
        check_hash(path, value)

    fresh_dir = ROOT/'outputs/teacher_trace_calibration/confirmation'
    fresh = joint['fresh_followups']['teacher_trace_calibration']
    assert fresh['n'] == 1000 and fresh['regraded_responses'] == 4000
    check_hash(fresh_dir/'execution_lock.json', fresh['execution_lock_sha256'])
    items = {}
    for mode in fc.MODES:
        raw = fresh_dir/mode/'items.jsonl'
        check_hash(raw, fresh['raw_sha256'][mode])
        items[mode] = [json.loads(line) for line in raw.read_text().splitlines()]
        result = lc.read(fresh_dir/mode/'result.json')
        assert result['items'] == items[mode]
        assert {k:v for k,v in result.items() if k != 'items'} == fresh['results'][mode]
        assert len(items[mode]) == 1000
        assert sum(row['correct'] for row in items[mode]) == result['correct']
        manifest = lc.read(fresh_dir/mode/'manifest.json')
        assert manifest['execution_lock_sha256'] == fresh['execution_lock_sha256']
        check_hash(fresh_dir/f'merge_audit_{mode}.json', manifest['merge_audit_sha256'])
        if mode != 'baseline':
            audit = lc.read(fresh_dir/f'merge_audit_{mode}.json')
            assert audit['development_weight_identity_verified']
            assert audit['saved_tensors_verified'] == 338
            development = ROOT/f'outputs/teacher_trace_calibration/merge_audit_{mode}.json'
            check_hash(development, audit['development_merge_audit_sha256'])
            assert audit['files_sha256'] == lc.read(development)['saved_sha256']
        for row in items[mode]:
            assert 1 <= row['generated_tokens'] <= 1024
            assert not row['hit_token_limit'] or row['generated_tokens'] == 1024
    baseline_ids = [r['problem_id'] for r in items['baseline']]
    assert all([r['problem_id'] for r in rows] == baseline_ids for rows in items.values())
    prior_ids = [r['problem_id'] for r in lc.read(tc.DATA/'fresh_test.json')]
    gsm_ids = [r['problem_id'] for r in lc.read(gr.DATA_PATH)]
    assert len(set(baseline_ids + prior_ids + gsm_ids)) == 3319

    inspection = lc.read(fresh_dir/'first_outcome_inspection.json')
    check_hash(fresh_dir/'summary.json', inspection['summary_sha256'])
    assert datetime.fromisoformat(inspection['created_at']) > datetime.fromisoformat(fresh['created_at'])
    assert all(n == 1000 for n in inspection['complete_arm_counts'].values())
    for study in ('detector_transfer', 'base_target_transfer'):
        assert not lc.read(ROOT/f'outputs/{study}/development_decision.json')['passes_advance_rule']
        assert not list((ROOT/f'outputs/{study}/confirmation').glob('*/items.jsonl'))

    pvalues = {}
    for key, row in joint['comparisons'].items():
        n = row['gained'] + row['lost']
        expected_p = binomtest(row['gained'], n, .5).pvalue if n else 1.
        assert math.isclose(row['p_value'], expected_p, rel_tol=1e-12, abs_tol=1e-30)
        pvalues[key] = expected_p
    primary = adjusted(pvalues)
    sensitivity = adjusted({**pvalues, **dict.fromkeys(joint['unexecuted_slots'], 1.)})
    assert len(sensitivity) == 14
    for key, row in joint['comparisons'].items():
        assert math.isclose(primary[key], row['joint_executed_family_holm_p'], rel_tol=1e-12)
        assert math.isclose(sensitivity[key], row['maximum_14_slot_holm_p'], rel_tol=1e-12)
        positive = row['mean_diff_pp'] is not None and row['mean_diff_pp'] > 0
        assert row['positive_significant_executed_family'] == (positive and primary[key] < .05)
        assert row['positive_significant_maximum_family'] == (positive and sensitivity[key] < .05)

    gradient_dir = OUT/'gradient_precision'
    gradient = lc.read(gradient_dir/'audit.json')
    check_hash(gradient_dir/'plan.json', gradient['plan_sha256'])
    for name, value in lc.read(gradient_dir/'plan.json')['configuration']['sha256'].items():
        check_hash(ROOT/name, value)
    table = (ROOT/'outputs/completed_research_tables.md').read_text()
    assert lc.sha(joint_path) in table
    result = {'created_at': datetime.now(timezone.utc).isoformat(), 'passed': True,
              'scope': 'Post-completion integrity and independent exact-p/Holm verification; no grading, fitting or hypothesis changes.',
              'confirmation_responses_previously_regraded': original_regrades + fresh['regraded_responses'],
              'distinct_test_problems': 3319, 'primary_comparisons': 10,
              'sensitivity_slots': 14, 'fresh_merge_tensors_verified_per_intervention': 338,
              'checked_artifact_sha256': checked, 'joint_summary_sha256': lc.sha(joint_path),
              'positive_significant_comparisons': [k for k,r in joint['comparisons'].items() if r['positive_significant_executed_family']]}
    destination = ROOT/'outputs/completed_research_audit.json'
    destination.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'checked_artifact_sha256'}, indent=2))


if __name__ == '__main__':
    main()

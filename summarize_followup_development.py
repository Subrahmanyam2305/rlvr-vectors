"""Publish completed development decisions; never load original GSM8K scores."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs'
STUDIES = {
    'detector_transfer': ('Fixed input, learned output', 'Instruct', 100),
    'base_target_transfer': ('Fixed weight transfer', 'General base, common configuration', 50),
    'teacher_trace_calibration': ('Teacher-trace scalar calibration', 'Instruct', 100),
}
MODES = ('baseline', 'svd', 'random', 'math_basis')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('Export HF_TOKEN before running scripts')
    # Refuse a partial cross-candidate table or premature outcome inspection.
    decisions = {s: read(OUT/s/'development_decision.json') for s in STUDIES}
    tables = ['# Completed follow-up development decisions', '',
              'These are exposed development sets used for fixed advance rules. '
              'Their accuracies are not fresh confirmation and should only be compared within each study.', '',
              '| Study | Target | n | Baseline | RLVR | Random | Mathematical | Advance |',
              '|---|---|---:|---:|---:|---:|---:|---|']
    audits, sources = {}, {}
    baseline_path = OUT/'transfer_calibration/fresh_test_baseline_vllm/result.json'
    original_baseline = read(baseline_path)['items'][:100]
    sources[str(baseline_path.relative_to(ROOT))] = sha(baseline_path)
    for study, (label, target, n) in STUDIES.items():
        decision = decisions[study]
        path = OUT/study/'development_decision.json'
        sources[str(path.relative_to(ROOT))] = sha(path)
        if decision['status'] == 'data_gate_failed':
            assert study == 'teacher_trace_calibration' and not decision['passes_advance_rule']
            tables.append(f'| {label} | {target} | — | — | — | — | — | Data gate failed |')
            audits[study] = {'status': 'data_gate_failed', 'curation': decision['curation_audit']}
            continue
        assert decision['status'] == 'development_only'
        values = decision['results']
        assert all(values[m]['total'] == n for m in MODES)
        cells = ' | '.join(f"{values[m]['correct']}/{n}" for m in MODES)
        status = 'Passed; fresh test required' if decision['passes_advance_rule'] else 'Failed; reserve unused'
        tables.append(f'| {label} | {target} | {n} | {cells} | {status} |')
        diagnostics = {}
        for mode in MODES:
            if mode == 'baseline' and study != 'base_target_transfer':
                items = original_baseline
            else:
                raw = OUT/study/f'development_{mode}/items.jsonl'
                items = [json.loads(line) for line in raw.read_text().splitlines()]
                expected = decision.get('raw_sha256', decision.get('raw_response_sha256'))[mode]
                assert sha(raw) == expected
                sources[str(raw.relative_to(ROOT))] = expected
            assert len(items) == n and sum(it['correct'] for it in items) == values[mode]['correct']
            lengths = [it['generated_tokens'] for it in items]
            diagnostics[mode] = {'n': n, 'correct': values[mode]['correct'],
                'boxed': sum(it['has_boxed'] for it in items),
                'token_limit': sum(it['hit_token_limit'] for it in items),
                'mean_generated_tokens': statistics.mean(lengths),
                'median_generated_tokens': statistics.median(lengths)}
        audits[study] = {'status': 'development_only', 'passes_advance_rule': decision['passes_advance_rule'],
                         'generation': diagnostics}
    for study, audit in audits.items():
        tables += ['', f'## {STUDIES[study][0]}', '']
        if audit['status'] == 'data_gate_failed':
            tables.append('No target fitting or development generation: the predeclared teacher-data gate failed.')
            continue
        tables += ['| Condition | Boxed | Token limit | Mean tokens | Median tokens |',
                   '|---|---:|---:|---:|---:|']
        for mode, d in audit['generation'].items():
            tables.append(f"| {mode} | {d['boxed']}/{d['n']} | {d['token_limit']}/{d['n']} | {d['mean_generated_tokens']:.2f} | {d['median_generated_tokens']:g} |")
    tables += ['', 'Development baselines for the fixed-input and teacher-trace studies reuse the same '
               '100 saved responses. The general-base study generates its own baseline. '
               'Counts in this table must not be added as independent test problems.', '']
    teacher = OUT/'teacher_trace_calibration'
    if decisions['teacher_trace_calibration']['status'] != 'data_gate_failed':
        curation = read(teacher/'curation_audit.json')
        sources[str((teacher/'curation_audit.json').relative_to(ROOT))] = sha(teacher/'curation_audit.json')
        tables += ['## Teacher-trace calibration and numerical audit', '',
                   f"The fixed {curation['attempts']}-attempt teacher budget retained "
                   f"{curation['retained']['train']} training and {curation['retained']['dev_loss']} development traces. "
                   f"Training has {curation['lengths']['train']['completion_tokens']:,} completion tokens per epoch; "
                   f"{curation['truncated_retained_traces']} retained traces were truncated.", '',
                   '| Basis | Initial NLL | Selected epoch | Adapter NLL | Merged NLL | Saved tensors checked |',
                   '|---|---:|---:|---:|---:|---:|']
        initial = []
        for mode in MODES[1:]:
            fp, mp = teacher/f'fit_{mode}.json', teacher/f'merge_audit_{mode}.json'
            fit, merge = read(fp), read(mp)
            assert merge['fit_sha256'] == sha(fp)
            assert abs(merge['adapter_dev_nll']-fit['selected']['dev_loss']) < 1e-5
            assert merge['saved_tensors_verified'] == 338
            initial.append(fit['history'][0]['dev_loss'])
            sources[str(fp.relative_to(ROOT))] = sha(fp)
            sources[str(mp.relative_to(ROOT))] = sha(mp)
            tables.append(f"| {mode} | {initial[-1]:.9f} | {fit['selected']['epoch']} | "
                          f"{merge['adapter_dev_nll']:.9f} | {merge['merged_dev_nll']:.9f} | "
                          f"{merge['saved_tensors_verified']} |")
        assert len(set(initial)) == 1
        tables += ['', 'Teacher-forced numerical agreement does not establish autoregressive engine equivalence.', '']
    summary = {'created_at': datetime.now(timezone.utc).isoformat(),
               'scope': 'Completed exposed development only; no original GSM8K outcomes loaded.',
               'studies': audits, 'source_files_sha256': sources}
    (OUT/'followup_development_summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    (OUT/'followup_development_tables.md').write_text('\n'.join(tables))
    print('\n'.join(tables))


if __name__ == '__main__':
    main()

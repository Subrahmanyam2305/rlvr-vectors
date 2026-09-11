"""Report only complete, audited joint results; no fitting or hypothesis changes."""
import hashlib
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_new_experiments import save

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs'
STUDY = 'teacher_trace_calibration'
NAMES = {'baseline': 'Baseline', 'random': 'Trained random',
         'math_basis': 'Learned Math basis', 'svd': 'Calibrated RLVR'}
COLORS = {'baseline': '#555555', 'random': '#bf7031',
          'math_basis': '#2f8a62', 'svd': '#2563a6'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def complete():
    joint = json.loads((OUT/'completed_research_summary.json').read_text())
    assert joint['status'] == 'all_committed_comparisons_complete'
    assert joint['executed_family_size'] == len(joint['comparisons']) == 10
    assert joint['maximum_family_size'] == 14
    for name, value in joint['source_summary_sha256'].items():
        assert sha(ROOT/name) == value, name
    fresh = joint['fresh_followups'][STUDY]
    assert fresh['status'] == 'completed_followup_confirmation'
    assert fresh['n'] == 1000 and fresh['regraded_responses'] == 4000
    assert all(r['total'] == 1000 for r in fresh['results'].values())
    return joint, fresh


def tables(joint, fresh):
    lines = ['# Completed research: final joint inference', '',
             'The primary family contains six original-study contrasts and four teacher-trace '
             'confirmation contrasts. The 14-slot correction is the separately specified sensitivity analysis. '
             'Development comparisons are not confirmatory.', '',
             '## Independent teacher-trace confirmation', '',
             '| Condition | Correct / 1,000 | Accuracy | Wilson 95% CI | Boxed | Token limit | Mean tokens |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for mode in ('baseline', 'random', 'math_basis', 'svd'):
        r, g = fresh['results'][mode], fresh['generation_diagnostics'][mode]
        lo, hi = r['wilson_ci']
        lines.append(f"| {NAMES[mode]} | {r['correct']} | {r['accuracy']:.2f}% | [{lo:.2f}, {hi:.2f}]% | "
                     f"{100*g['boxed_rate']:.2f}% | {100*g['token_limit_rate']:.2f}% | {g['mean_generated_tokens']:.2f} |")
    subset = fresh['baseline_boxed_subset']
    lines += ['', f"The baseline-boxed subset contains {subset['baseline']['total']} problems. "
              'Correct counts (baseline / RLVR / random / mathematical): '
              + ' / '.join(str(subset[m]['correct']) for m in ('baseline', 'svd', 'random', 'math_basis')) + '.', '',
              'Unboxed responses count as incorrect. Bootstrap intervals are pointwise, not simultaneous.', '',
              '## All ten primary contrasts', '',
              '| Study and contrast | Gains | Regressions | Difference | Paired 95% CI | Exact p | Holm, 10 tests | Holm, 14 slots |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key, r in joint['comparisons'].items():
        if key.startswith(STUDY+'_'):
            scope, contrast = 'Teacher MATH', key.removeprefix(STUDY+'_')
        else:
            benchmark, contrast = key.split('_', 1)
            scope = 'Original '+benchmark.upper()
        comparator = contrast.removeprefix('svd_vs_')
        compared = ('baseline, boxed subset' if comparator == 'baseline_boxed'
                    else NAMES[comparator].lower())
        label = scope+': RLVR − '+compared
        if r['mean_diff_pp'] is None:
            delta, interval = 'Not estimable', '—'
        else:
            delta = f"{r['mean_diff_pp']:+.2f} pp"
            interval = f"[{r['ci_low_pp']:.2f}, {r['ci_high_pp']:.2f}] pp"
        lines.append(f"| {label} | {r['gained']} | {r['lost']} | {delta} | {interval} | "
                     f"{r['p_value']:.6g} | {r['joint_executed_family_holm_p']:.6g} | "
                     f"{r['maximum_14_slot_holm_p']:.6g} |")
    lines += ['', '## Prespecified teacher-transfer criteria', '',
              '| Criterion | Ten-test family | Fourteen-slot sensitivity |', '|---|---|---|']
    for label, needed in [
        ('Improves over baseline and random', ('baseline', 'random')),
        ('Also exceeds learned mathematical directions', ('baseline', 'random', 'math_basis')),
        ('Also improves within baseline-boxed problems', ('baseline', 'random', 'baseline_boxed')),
        ('All four primary comparisons', ('baseline', 'random', 'math_basis', 'baseline_boxed')),
    ]:
        values = []
        for field in ('positive_significant_executed_family', 'positive_significant_maximum_family'):
            values.append('Pass' if all(joint['comparisons'][f'{STUDY}_svd_vs_{c}'][field] for c in needed) else 'Not established')
        lines.append(f"| {label} | {' | '.join(values)} |")
    lines += ['', 'These criteria do not establish general transfer across model families or source checkpoints. '
              'The primary endpoint combines correctness and requested-format compliance.', '',
              f"Joint summary SHA-256: `{sha(OUT/'completed_research_summary.json')}`.", '']
    (OUT/'completed_research_tables.md').write_text('\n'.join(lines))


def plot(joint, fresh):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={'width_ratios': [1, 1.25]})
    modes = ('baseline', 'random', 'math_basis', 'svd')
    for y, mode in enumerate(modes):
        r = fresh['results'][mode]
        lo, hi = r['wilson_ci']
        ax.errorbar(r['accuracy'], y, xerr=[[r['accuracy']-lo], [hi-r['accuracy']]],
                    fmt='o', color=COLORS[mode], capsize=4)
        ax.annotate(f"{r['accuracy']:.1f}%", (r['accuracy'], y), xytext=(0, 10),
                    textcoords='offset points', ha='center', fontsize=9)
    ax.set(yticks=range(4), yticklabels=[NAMES[m] for m in modes], ylim=(-.5, 3.6),
           xlabel='Accuracy (%) · Wilson 95% CI\nUnboxed responses count as incorrect')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=.2)
    comparators = ('baseline', 'random', 'math_basis', 'baseline_boxed')
    subset_n = fresh['baseline_boxed_subset']['baseline']['total']
    labels = ['RLVR − baseline', 'RLVR − trained random', 'RLVR − learned Math basis',
              f'RLVR − baseline\nBaseline-boxed subset (n={subset_n})']
    lows, highs = [], []
    for y, comparator in enumerate(comparators):
        r = joint['comparisons'][f'{STUDY}_svd_vs_{comparator}']
        if r['mean_diff_pp'] is None:
            bx.text(0, y, 'Not estimable', ha='center')
            continue
        value, lo, hi = r['mean_diff_pp'], r['ci_low_pp'], r['ci_high_pp']
        lows.append(lo); highs.append(hi)
        bx.errorbar(value, y, xerr=[[value-lo], [hi-value]], fmt='o', capsize=4,
                    color='#2563a6' if comparator != 'baseline_boxed' else '#666666')
        bx.annotate(f"Holm p={r['joint_executed_family_holm_p']:.3g}", (value, y),
                    xytext=(0, 10), textcoords='offset points', ha='center', fontsize=8.5)
    bx.axvline(0, color='black', linestyle='--', linewidth=.8)
    bx.set(yticks=range(4), yticklabels=labels, ylim=(-.5, 3.6),
           xlim=(min(min(lows), 0)-2, max(max(highs), 0)+2),
           xlabel='Paired difference (pp) · Pointwise 95% bootstrap CI\nHolm correction over all ten primary tests')
    bx.invert_yaxis()
    bx.grid(axis='x', alpha=.2)
    fig.suptitle('Teacher-trace calibration · Independent MATH confirmation, 1,000 new problems', fontsize=12)
    fig.tight_layout()
    save(fig, 'fig12_teacher_confirmation')


def main():
    assert os.environ.get('HF_TOKEN'), 'Export HF_TOKEN before running scripts'
    joint, fresh = complete()
    tables(joint, fresh)
    plot(joint, fresh)
    print(OUT/'completed_research_tables.md')


if __name__ == '__main__':
    main()

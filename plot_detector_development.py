"""Plot the completed, explicitly exposed development follow-up."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from plot_new_experiments import save


def main():
    out = Path(__file__).resolve().parent/'outputs/detector_transfer'
    decision = json.loads((out/'development_decision.json').read_text())
    assert decision['status'] == 'development_only'
    styles = {'svd': ('RLVR input', '#2563a6'), 'random': ('Random input', '#bf7031'),
              'math_basis': ('Mathematical input', '#2f8a62')}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8))
    for mode, (label, color) in styles.items():
        fit = json.loads((out/f'fit_{mode}.json').read_text())
        ax.plot([x['epoch'] for x in fit['history']], [x['dev_loss'] for x in fit['history']],
                color=color, label=label, marker='o')
        selected = fit['selected']
        ax.scatter([selected['epoch']], [selected['dev_loss']], s=130, facecolors='none', edgecolors=color)
    ax.set(xlabel='Training epoch', ylabel='Development completion NLL', xticks=[0, 1, 2])
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    modes = ['baseline', *styles]
    values = [decision['results'][m]['correct'] for m in modes]
    colors = ['#555555'] + [styles[m][1] for m in styles]
    bars = bx.bar(range(4), values, color=colors, width=.65)
    bx.bar_label(bars, labels=[f'{v}/100' for v in values], padding=4)
    bx.set(xticks=range(4), xticklabels=['Baseline', 'RLVR', 'Random', 'Math'],
        xlabel='Frozen input direction; trained target output', ylabel='Correct answers on exposed development',
        ylim=(0, 100))
    bx.grid(axis='y', alpha=.2)
    status = 'passed' if decision['passes_advance_rule'] else 'failed'
    fig.suptitle(f'Fixed-input transfer · development selection only · advance criterion {status}', fontsize=11)
    fig.tight_layout()
    save(fig, 'fig11_detector_development')


if __name__ == '__main__':
    main()

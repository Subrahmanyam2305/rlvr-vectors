"""Audit all problem partitions without loading model outputs or scores."""
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def identity(problem, normalized=False):
    if normalized:
        problem = re.sub(r"\s*Let's think step by step.*$", "", problem, flags=re.I)
        problem = re.sub(r"[^a-z0-9]", "", problem.lower())
    else:
        problem = re.sub(r"\s+", "", problem)
    return hashlib.sha256(problem.encode()).hexdigest()


def main():
    if not os.environ.get('HF_TOKEN'):
        raise RuntimeError('Export HF_TOKEN before running scripts')
    paths = {'historical_math500': 'data/math500.json',
             'human_train': 'data/transfer_calibration/train.json',
             'human_dev_loss': 'data/transfer_calibration/dev_loss.json',
             'original_math_confirmation': 'data/transfer_calibration/fresh_test.json'}
    paths.update({f'{study}_reserve': f'data/{study}/reserve_test.json'
                  for study in ('detector_transfer', 'base_target_transfer', 'teacher_trace_calibration')})
    rows = {name: read(ROOT/path) for name, path in paths.items()}
    hashes = {name: {kind: [identity(p['problem'], kind == 'normalized') for p in data]
                    for kind in ('whitespace', 'normalized')} for name, data in rows.items()}
    source = set(read(ROOT/'outputs/transfer_calibration/source_training_overlap_audit.json')['source_normalized_hashes'])
    duplicate_counts = {name: {kind: len(values)-len(set(values)) for kind, values in kinds.items()}
                        for name, kinds in hashes.items()}
    pairwise = {f'{a}__{b}': {kind: len(set(hashes[a][kind]) & set(hashes[b][kind]))
                            for kind in ('whitespace', 'normalized')}
                for a, b in itertools.combinations(paths, 2)}
    source_matches = {name: len(source & set(kinds['normalized'])) for name, kinds in hashes.items()}
    # Original artifacts are audited as they exist. New reserves must satisfy
    # the stricter normalization rule against every other partition.
    for pair, counts in pairwise.items():
        if '_reserve' in pair:
            assert not any(counts.values()), (pair, counts)
    for name in paths:
        if name.endswith('_reserve'):
            assert not any(duplicate_counts[name].values()) and source_matches[name] == 0
    original = hashes['original_math_confirmation']['whitespace']
    reuse = {}
    for study in ('detector_transfer', 'teacher_trace_calibration'):
        values = [identity(p['problem']) for p in read(ROOT/f'data/{study}/development.json')]
        assert values == original[:100]
        reuse[study] = {'n': 100, 'source': 'first 100 original MATH confirmation problems'}
    base = read(ROOT/'data/base_target_transfer/development.json')
    assert len(base) == 50
    assert {identity(p['problem']) for p in base} <= set(hashes['historical_math500']['whitespace'])
    reuse['base_target_transfer'] = {'n': 50, 'source': 'historical MATH500 validation split'}
    teacher_inputs = read(ROOT/'data/teacher_trace_calibration/teacher_inputs.json')
    expected = rows['human_train'] + rows['human_dev_loss']
    assert [identity(p['problem']) for p in teacher_inputs] == [identity(p['problem']) for p in expected]
    audit = {'created_at': datetime.now(timezone.utc).isoformat(),
             'scope': 'Input-only audit; no generation outcomes loaded. Does not rule out semantic duplication or pretraining contamination.',
             'n_by_partition': {k: len(v) for k, v in rows.items()},
             'within_partition_duplicate_counts': duplicate_counts,
             'between_partition_overlap_counts': pairwise,
             'source_training_prompt_matches': source_matches,
             'intentional_development_reuse': reuse,
             'teacher_inputs_match_original_256_train_plus_64_dev': True,
             'partition_file_sha256': {name: hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
                                       for name, path in paths.items()}}
    destination = ROOT/'outputs/study_partition_audit.json'
    destination.write_text(json.dumps(audit, indent=2)+'\n')
    print(json.dumps({k: audit[k] for k in ('n_by_partition', 'within_partition_duplicate_counts',
                                          'source_training_prompt_matches')}, indent=2))
    print('Pairwise overlaps:', {k: v for k, v in pairwise.items() if any(v.values())})
    print('Input-only partition audit saved:', destination)


if __name__ == '__main__':
    main()

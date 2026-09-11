"""Remove only this study's audited, regenerable development checkpoint."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'outputs/teacher_trace_calibration'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    assert os.environ.get('HF_TOKEN'), 'Export HF_TOKEN before running scripts'
    decision = OUT/'development_decision.json'
    result = read(decision)
    assert result['status'] == 'development_only'
    assert all(r['total'] == 100 for r in result['results'].values())
    merged = OUT/'disposable_merged'
    record = OUT/'disposable_checkpoint_cleanup.json'
    if not merged.exists():
        assert record.is_file()
        return
    assert not merged.is_symlink()
    assert (merged/'owned_by_teacher_trace_calibration').is_file()
    audits = {m: read(OUT/f'merge_audit_{m}.json') for m in ('svd', 'random', 'math_basis')}
    assert all(a['saved_tensors_verified'] == 338 for a in audits.values())
    assert read(merged/'intervention.json') == audits['math_basis']
    for name, value in audits['math_basis']['saved_sha256'].items():
        assert sha(merged/name) == value
    files = list(merged.rglob('*'))
    assert not any(p.is_symlink() for p in files)
    removed = {str(p.relative_to(merged)): p.stat().st_size for p in files if p.is_file()}
    metadata = {'created_at': datetime.now(timezone.utc).isoformat(),
                'path': str(merged.relative_to(ROOT)), 'removed_files_bytes': removed,
                'total_bytes': sum(removed.values()), 'decision_sha256': sha(decision),
                'preserved': 'Compact fits, factors, selected-fit locks, merge audits and all raw responses.'}
    shutil.rmtree(merged)
    record.write_text(json.dumps(metadata, indent=2)+'\n')
    print(f"Removed {metadata['total_bytes']:,} bytes of owned disposable checkpoint; audits retained.")


if __name__ == '__main__':
    main()

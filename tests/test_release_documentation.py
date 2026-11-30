"""Check publication bindings and aggregate provenance, without private data."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def test_current_paper_bindings_and_public_contents():
    binding = read('contracts/paper_binding.json')
    release = read('RELEASE_MANIFEST.json')
    results = read('contracts/paper_result_contract.json')
    assert (binding['main_pages'], binding['supplement_pages']) == (14, 9)
    assert binding['main_pdf_sha256'] == release['main_pdf_sha256'] == results['paper_pdf_sha256']
    assert binding['supplement_pdf_sha256'] == release['supplement_pdf_sha256']
    assert len(bytes.fromhex(binding['supplement_pdf_sha256'])) == 32
    assert binding['paper_pdfs_in_repository'] is False
    assert binding['manuscript_sources_in_repository'] is False
    assert binding['dream_expansion'] == 'Deep Radar Experts for Adaptive Multimodal BEV Localization'
    assert not any(name.startswith('paper/') for name in release['files'])


@pytest.mark.parametrize('name', ['paper/tables/example.txt', 'docs/MAIN.PDF', 'evidence/supplement.TeX', 'submission.zip', 'plots/figure.png'])
def test_reproduction_package_rejects_paper_assets(name):
    from scripts.build_reproducibility_package import validate_public_paths

    with pytest.raises(ValueError, match='excluded'):
        validate_public_paths([name])


def test_numerical_export_does_not_copy_manuscript_assets(tmp_path):
    from scripts.export_paper_results import export

    dest = tmp_path / 'export'
    export(dest)
    assert {p.name for p in dest.iterdir()} == {
        'locked_summary.csv', 'locked_per_sequence.json', 'cruw_fusion.csv',
        'cruw_baseline_selection.csv', 'carrada.csv', 'visual_conflict_sweep.csv', 'provenance.json',
    }


def test_cruw_selection_uses_bearing_aligned_reloads():
    selection = read('contracts/paper_result_contract.json')['cruw_bearing_aligned']
    assert selection['development_frames'] == 1074 and not selection['official_test_read']
    runs = {(r['anchor'], r['method']): r for r in selection['runs']}
    assert len(selection['runs']) == len(runs) == 6
    for anchor in ('gg_srre', 'pbmhbr'):
        for method in ('rcrosnet', 'crn', 'rcbevdet'):
            row = runs[anchor, method]
            legacy = read(f'evidence/public_sequence_transfer/cruw/public_baselines/{anchor}/{method}.json')
            assert row['stopped_epoch'] - row['best_epoch'] == 5
            assert row['checkpoint_sha256'] != legacy['checkpoint_sha256']
            assert all(len(bytes.fromhex(row[k])) == 32 for k in ('checkpoint_sha256', 'source_report_sha256'))
    row = runs['gg_srre', 'rcrosnet']
    assert row['best_epoch'] == 1 and row['dev_ap_0p30'] == pytest.approx(0.7201242128771457)


def test_training_stop_counts_from_aggregate_curves():
    folder = ROOT / 'evidence/training_stopping'
    with (folder / 'epoch_metrics.csv').open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    with (folder / 'stopping_summary.csv').open(encoding='utf-8', newline='') as handle:
        summary = list(csv.DictReader(handle))
    assert len(rows) == 82 and len(summary) == 12
    for run in summary:
        values = sorted((r for r in rows if r['model'] == run['model']), key=lambda r: int(r['epoch']))
        best, best_epoch, count = None, None, 0
        for i, record in enumerate(values):
            value = float(record['value'])
            improved = best is None or (value > best if run['direction'] == 'max' else value < best)
            if improved:
                best, best_epoch, count = value, int(record['epoch']), 0
            else:
                count += 1
            assert count == int(record['consecutive_non_improving'])
            if i < len(values) - 1:
                assert count < int(run['patience'])
        assert best_epoch == int(run['best_epoch'])
        assert len(values) == int(run['stopped_epoch'])
        assert count == int(run['patience']) == int(run['trailing_non_improving'])


def test_clean_replays_remain_distinct_and_bound():
    for name in ('operator_clean', 'stress_clean'):
        receipt = read(f'evidence/development_replays/{name}.json')
        assert receipt['frames'] == 9969
        assert receipt['replay_checkpoint']['loaded'] is False
        assert receipt['upstream_candidate_checkpoint']['sha256'] is None
        assert receipt['new_inference'] is False and receipt['locked_test_access'] is False
        for path, expected in receipt['implementation_bindings'].items():
            assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected
    operator = read('evidence/development_replays/operator_clean.json')
    report = read(operator['report']['path'])
    assert operator['metrics']['protected'] == report['arms']['local_posterior_guarded']
    stress = read('evidence/development_replays/stress_clean.json')
    for arm, source in stress['reports'].items():
        assert hashlib.sha256((ROOT / source['path']).read_bytes()).hexdigest() == source['sha256']
        assert stress['metrics'][arm]['ap_0p3m'] == read(source['path'])['guarded_fusion']['ap_0p3m']
    assert operator['metrics']['protected']['ap_0p3m'] != stress['metrics']['protected']['ap_0p3m']

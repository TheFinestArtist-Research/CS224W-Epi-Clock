"""Independently reconstruct feature overlap using incidence-matrix products."""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from ri13_stability_zr import load_cache, publish, sha


def main():
    """Verify recorded pairs/frequencies and summarize three dependent split seeds."""
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    args = p.parse_args()
    run = Path(args.run)
    path = run / 'ri13_stability_audit.json'
    result = json.loads(path.read_text())
    registration = result['registration']
    assert sha(Path(__file__).with_name('ri13_stability_zr.py')) == registration['source_sha256']
    for name, expected in registration['input_sha256'].items():
        assert sha(Path(name)) == expected
    units = registration['units']
    arrays = {family: [] for family in result['families']}
    for unit in units:
        base = load_cache(run / unit / 'prepared.pt')
        arrays['legacy_en_support'].append(np.asarray(base['cols']))
        del base
        cache = load_cache(run / unit / 'ri21_prepared.pt')
        for family in ['pooled2000', 'within2000', 'union2000']:
            arrays[family].append(np.asarray(cache[family]['cols']))
        del cache
        fixed = load_cache(run / unit / 'RI09D/full/prepared.pt')
        arrays['fixed_alpha_support'].append(np.asarray(fixed['cols']))
        del fixed
    summary = {}
    for family, rows in arrays.items():
        report = result['families'][family]
        universe = np.unique(np.concatenate(rows))
        incidence = np.zeros((15, len(universe)), dtype=np.int32)
        for i, row in enumerate(rows):
            assert len(np.unique(row)) == len(row)
            incidence[i, np.searchsorted(universe, row)] = 1
        common = incidence @ incidence.T
        sizes = incidence.sum(1)
        assert len(report['pairs']) == 105
        for pair in report['pairs']:
            i, j = units.index(pair['a']), units.index(pair['b'])
            union = int(sizes[i] + sizes[j] - common[i, j])
            assert pair['common'] == common[i, j] and pair['union'] == union
            assert abs(pair['jaccard'] - common[i, j] / union) < 1e-14
            assert abs(pair['overlap_fraction_of_smaller'] - common[i, j] / min(sizes[i], sizes[j])) < 1e-14
        frequency = incidence.sum(0)
        assert len(universe) == report['distinct_features']
        assert int((frequency == 15).sum()) == report['features_in_all_15']
        assert {str(n): int((frequency == n).sum()) for n in range(1, 16)} == report['selection_frequency_histogram']
        for i, unit in enumerate(units):
            assert report['feature_counts'][unit] == sizes[i]
        seed_means = []
        for seed in range(3):
            values = [pair['jaccard'] for pair in report['pairs']
                      if pair['a'].startswith(f's{seed}_') and pair['b'].startswith(f's{seed}_')]
            assert len(values) == 10
            seed_means.append(statistics.mean(values))
        summary[family] = dict(within_seed_jaccard_means=seed_means,
                               mean=statistics.mean(seed_means),
                               sample_sd=statistics.stdev(seed_means),
                               min_features=int(sizes.min()), max_features=int(sizes.max()),
                               features_in_all_15=report['features_in_all_15'])
    verification = dict(passed=True, families=summary, pairs_verified=525,
                        method='Independent int32 incidence matrix multiplication and column frequencies',
                        interpretation='Descriptive three-split-seed statistics; repeated cohorts, dependent pairs, no confidence interval or MAE causation',
                        audit_sha256=sha(path), verifier_sha256=sha(Path(__file__)))
    publish(verification, run / 'ri13_stability_verification.json')
    print(json.dumps(verification, indent=2))


if __name__ == '__main__':
    main()

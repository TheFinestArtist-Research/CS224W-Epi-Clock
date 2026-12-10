"""Describe existing CpG-set stability without fitting or selecting any predictor."""
import argparse
import hashlib
import itertools
import json
import os
import statistics
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def sha(path):
    """Fingerprint a local artifact without retaining its full bytes."""
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def publish(value, path):
    """Atomically publish one complete JSON artifact."""
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def indices(value):
    """Require a nonempty, unique one-dimensional integer index set."""
    a = np.asarray(value)
    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer):
        raise ValueError('Expected one-dimensional integer indices')
    result = set(map(int, a))
    if not result or len(result) != len(a) or min(result) < 0:
        raise ValueError('Empty, duplicate or negative indices')
    return result


def compare(a, b):
    """Report overlap without assuming equal feature budgets."""
    common = len(a & b)
    return dict(common=common, union=len(a | b),
                jaccard=common / len(a | b),
                overlap_fraction_of_smaller=common / min(len(a), len(b)))


def describe(values):
    """Describe dependent pairs; these are not independent-sample estimates."""
    return dict(n=len(values), mean=statistics.mean(values),
                minimum=min(values), maximum=max(values))


def load_cache(path):
    """Restrict local cache loading to tensors and explicit NumPy array types."""
    allowed = [np._core.multiarray._reconstruct, np.ndarray, np.dtype,
               np.dtypes.Int64DType, np.dtypes.Int32DType,
               np.dtypes.Float32DType, np.dtypes.Float64DType,
               np.dtypes.ObjectDType, np.dtypes.StrDType]
    with torch.serialization.safe_globals(allowed):
        return torch.load(path, map_location='cpu', weights_only=True)


def main():
    """Audit 15 fixed local units; never read prediction or scoring-result files."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    run = Path(args.run).resolve()
    units = [f's{i // 5}_f{i % 5}' for i in range(15)]
    if json.loads((run / 'manifest.json').read_text())['units'] != 15:
        raise ValueError('Expected the registered 3-seed by 5-unit design')
    paths = {name: [run / name / 'prepared.pt',
                    run / name / 'ri21_prepared.pt',
                    run / name / 'RI09D/full/prepared.pt'] for name in units}
    registration = dict(
        idea='RI-13-A existing-panel stability diagnostic', units=units,
        source_sha256=sha(Path(__file__)),
        input_sha256={str(p): sha(p) for pp in paths.values() for p in pp},
        scope='Descriptive audit only; no fit, prediction, age-label access or model choice',
        exposure='Late diagnostic after earlier internal model outcomes; not prospective',
        legacy_support='Legacy EN alpha/support depend on validation labels; not fit-only',
        fixed_support='RI09D support uses fitting rows and fixed alpha fraction .01',
        inference='Overlapping training cohorts and repeated units make pairs dependent; no significance or independent seed interpretation')
    mp = run / 'ri13_stability_manifest.json'
    if mp.exists():
        if json.loads(mp.read_text()) != registration:
            raise ValueError('Stability registration drift')
    else:
        publish(registration, mp)
    torch.set_num_threads(1)
    panels = {}
    fit_rows = {}
    graph_manifest = json.loads((run / 'ri04d_manifest.json').read_text())
    for name in units:
        if (run / 'STOP').exists():
            return
        basepath, panelpath, fixedpath = paths[name]
        if sha(panelpath) != graph_manifest['inputs'][name]['cache']:
            raise ValueError('Registered graph input mismatch')
        # Use only feature and fitting-row indices from our existing local caches.
        base = load_cache(basepath)
        fit_rows[name] = indices(base['rows']['fit'])
        panels[name] = {'legacy_en_support': indices(base['cols'])}
        del base
        cache = load_cache(panelpath)
        for family in ['pooled2000', 'within2000', 'union2000']:
            if indices(cache[family]['rows']['fit']) != fit_rows[name]:
                raise ValueError('Panel fitting rows differ')
            panels[name][family] = indices(cache[family]['cols'])
        del cache
        fixed = load_cache(fixedpath)
        if indices(fixed['rows']['fit']) != fit_rows[name]:
            raise ValueError('Fixed-support fitting rows differ')
        panels[name]['fixed_alpha_support'] = indices(fixed['cols'])
        del fixed
    reports = {}
    for family in panels[units[0]]:
        pairs = [dict(a=a, b=b, same_split_seed=a[:2] == b[:2],
                      fitting_row_jaccard=compare(fit_rows[a], fit_rows[b])['jaccard'],
                      **compare(panels[a][family], panels[b][family]))
                 for a, b in itertools.combinations(units, 2)]
        freq = Counter(v for name in units for v in panels[name][family])
        reports[family] = dict(
            feature_counts={name: len(panels[name][family]) for name in units},
            features_in_all_15=sum(n == 15 for n in freq.values()),
            distinct_features=len(freq),
            selection_frequency_histogram={str(n): sum(v == n for v in freq.values())
                                           for n in range(1, 16)},
            pairwise_jaccard=describe([p['jaccard'] for p in pairs]), pairs=pairs)
    result = dict(registration=registration, families=reports,
                  scientific_results_changed=False,
                  interpretation='Set overlap describes instability/coverage, not an explanation of MAE or evidence that one selector generalizes better')
    publish(result, run / 'ri13_stability_audit.json')
    print(json.dumps({k: {f: v[f] for f in ['features_in_all_15', 'distinct_features',
                                          'pairwise_jaccard']}
                      for k, v in reports.items()}, indent=2))


if __name__ == '__main__':
    main()

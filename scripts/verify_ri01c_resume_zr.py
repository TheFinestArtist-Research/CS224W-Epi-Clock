"""Exercise actual EN block recovery, inherited-parent identity and drift guards."""
import tempfile
import time
from threading import Event, Lock
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import ElasticNet
from threadpoolctl import threadpool_limits

import ri01c_convergence_zr as driver
from ri01c_replay_zr import certificate, replay


def cache_parallel_checks():
    """Reproduce the former safe-globals race and verify real concurrent cache reads."""
    with tempfile.TemporaryDirectory(prefix='ri01c-cache-race-') as directory:
        root = Path(directory)
        a, b = root / 'a.pt', root / 'b.pt'
        data = dict(cols=np.arange(12), x_fit=torch.arange(24).reshape(2, 12))
        torch.save(data, a)
        torch.save(data, b)
        legacy = driver.load_cache
        assert np.array_equal(legacy(a)['cols'], data['cols'])
        entered, other_finished = Event(), Event()
        original = torch.load
        def gated(path, *args, **kwargs):
            """Force a second safe-globals context to exit before the first unpickles."""
            if Path(path) == a:
                entered.set()
                assert other_finished.wait(10)
            return original(path, *args, **kwargs)
        def second():
            """Exit a matching global allowlist context while another remains open."""
            assert entered.wait(10)
            try:
                return legacy(b)
            finally:
                other_finished.set()
        reproduced = False
        torch.load = gated
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(legacy, a)
                latter = pool.submit(second)
                latter.result()
                try:
                    first.result()
                except Exception as error:
                    assert 'Weights only load failed' in str(error)
                    reproduced = True
        finally:
            torch.load = original
        print(f'Legacy process-global safe-globals context race reproduced={reproduced}', flush=True)
        gate = Lock()
        live, maximum = 0, 0
        def observed(path):
            """Observe actual NumPy unpickling under the production cache lock."""
            nonlocal live, maximum
            with gate:
                live += 1
                maximum = max(maximum, live)
            try:
                time.sleep(.005)
                return legacy(path)
            finally:
                with gate:
                    live -= 1
        driver.load_cache = observed
        try:
            with ThreadPoolExecutor(max_workers=4) as pool:
                values = list(pool.map(driver.load_panel, [a, b] * 16))
        finally:
            driver.load_cache = legacy
        assert maximum == 1 and len(values) == 32
        assert all(np.array_equal(v['cols'], data['cols']) and torch.equal(v['x_fit'], data['x_fit']) for v in values)
        print('Four-worker32 actual safe NumPy/tensor cache loads and unchanged arrays PASS', flush=True)


def main():
    """Test both weightings at nonterminal and final checkpoint boundaries."""
    rng = np.random.default_rng(871)
    cache_parallel_checks()
    x = rng.normal(size=(100, 20)).astype(np.float32)
    x[:, 10:] = x[:, :10] + rng.normal(0, .001, (100, 10))
    y = (x[:, 0] + .3 * x[:, 1] + rng.normal(0, .1, 100)).astype(np.float32)
    c = dict(x_fit=torch.tensor(x), y_fit=torch.tensor(y))
    groups = np.repeat(['a', 'b', 'c'], [50, 30, 20])
    with threadpool_limits(limits=2), tempfile.TemporaryDirectory(prefix='ri01c-recovery-') as directory:
        root = Path(directory)
        expected = {}
        parents = {}
        for weighted in [False, True]:
            parent = dict(coef=torch.zeros(20, dtype=torch.float64), intercept=0.,
                          config=dict(alpha=.001, l1_ratio=.5), weighted=weighted,
                          converged=False, dual_gap=float('inf'))
            settings = dict(max_blocks=3, iterations=2, tol=1e-12)
            full = driver.refine(c, groups, parent, root / f'full{weighted}', root / 'STOP', 'pinned', **settings)
            expected[weighted] = full
            certificate(c, groups, full)
            assert full['extra_block'] == 2 and full['finished'] and not full['converged']
            for boundary in [0, 2]:
                folder = root / f'resume{weighted}_{boundary}'
                def crash(state):
                    """Interrupt after the selected durable state, before done publication."""
                    if state['extra_block'] == boundary:
                        raise InterruptedError('synthetic checkpoint interruption')
                try:
                    driver.refine(c, groups, parent, folder, root / 'STOP', 'pinned', hook=crash, **settings)
                    raise AssertionError('Expected interruption')
                except InterruptedError:
                    pass
                resumed = driver.refine(c, groups, parent, folder, root / 'STOP', 'pinned', **settings)
                assert torch.equal(full['coef'], resumed['coef'])
                for key in ['intercept', 'dual_gap', 'converged', 'extra_iterations', 'extra_block']:
                    assert full[key] == resumed[key]
                assert (folder / 'done.json').exists()
                try:
                    driver.refine(c, groups, parent, folder, root / 'STOP', 'changed', **settings)
                    raise AssertionError('Input drift was accepted')
                except AssertionError as error:
                    assert 'drift' in str(error)
            weights = np.r_[np.repeat(100 / 150, 50), np.repeat(100 / 90, 30), np.repeat(100 / 60, 20)] if weighted else np.ones(100)
            fitted = ElasticNet(alpha=.01, l1_ratio=.5, tol=1e-6, max_iter=10000).fit(x.astype(float), y.astype(float), sample_weight=weights)
            assert fitted.n_iter_ < 10000
            inherited = dict(coef=torch.tensor(fitted.coef_), intercept=float(fitted.intercept_),
                             config=dict(alpha=.01, l1_ratio=.5), weighted=weighted,
                             converged=True, dual_gap=float(fitted.dual_gap_))
            parents[weighted] = dict(inherited, finished=True)
            carried = driver.refine(c, groups, inherited, root / f'carry{weighted}', root / 'STOP', 'carry')
            assert torch.equal(carried['coef'], inherited['coef'])
            assert carried['intercept'] == inherited['intercept'] and carried['extra_iterations'] == 0
            assert carried['extra_block'] == -1 and carried['inherited_converged']
            certificate(c, groups, carried)
            print(f'weighted={weighted}: intermediate/final recovery, input guard and converged-parent identity PASS')
        def parallel(weighted):
            """Run one private solver without sharing mutable arrays or checkpoints."""
            parent = dict(coef=torch.zeros(20, dtype=torch.float64), intercept=0.,
                          config=dict(alpha=.001, l1_ratio=.5), weighted=weighted,
                          converged=False, dual_gap=float('inf'))
            return driver.refine(c, groups, parent, root / f'parallel{weighted}', root / 'STOP',
                                 'pinned', max_blocks=3, iterations=2, tol=1e-12)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(parallel, [False, True]))
        for weighted, actual in zip([False, True], results):
            assert torch.equal(actual['coef'], expected[weighted]['coef'])
            assert actual['dual_gap'] == expected[weighted]['dual_gap']
        print('Independent augmented-design dual certificates and serial/parallel exact coefficients PASS')
        unit = root / 's0_f0'
        unit.mkdir()
        cache = dict(c, x_va=torch.tensor(x[:10]), x_sc=torch.tensor(x[10:20]),
                     rows=dict(fit=np.arange(100)), age_va=np.arange(10, dtype=float),
                     age_sc=np.arange(10, 20, dtype=float),
                     cohorts_va=np.repeat('v', 10), cohorts_sc=np.repeat('s', 10))
        torch.save(cache, unit / 'prepared.pt')
        torch.save(dict(pooled2000=cache), unit / 'ri21_prepared.pt')
        registration = dict(inputs={}, entries=[], samples_sha256='synthetic', folds_sha256='synthetic')
        rows = []
        for weighted in [False, True]:
            for panel in ['support', 'pooled2000']:
                name = 'RI01B_' + ('RI06_EN_weighted_' if weighted else 'RI01_EN_') + panel
                folder = unit / name
                folder.mkdir()
                torch.save(parents[weighted], folder / 'last.pt')
                path = unit / ('ri21_prepared.pt' if panel == 'pooled2000' else 'prepared.pt')
                entry = dict(unit=unit.name, origin_model=name,
                             origin=str((folder / 'last.pt').relative_to(root)),
                             cache=str(path.relative_to(root)))
                registration['entries'].append(entry)
                for f in [folder / 'last.pt', path]:
                    registration['inputs'][str(f.relative_to(root))] = driver.sha(f)
        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(lambda entry: driver.run_arm(entry, root, groups, registration), registration['entries']))
        driver.publish(rows, unit / 'ri01c_results.json')
        report = replay(unit, root, registration, groups)
        assert report['passed'] and len(report['models']) == 4
        assert all(v['inherited'] and v['converged'] for v in report['models'])
        print('Actual four-arm unit publication and independent prediction/certificate replay PASS')
        (root / 'STOP').touch()
        assert driver.refine(c, groups, parent, root / 'stopped', root / 'STOP', 'stop') is None
        assert not (root / 'stopped').exists()
        print('STOP-before-work guard PASS')


if __name__ == '__main__':
    main()

"""Check actual CUDA raw-year PLE recovery and complete-unit publication rules."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import ri18f_year_ple_zr as driver
import ri18f_replay_zr as auditor


def same(a, b):
    """Compare every saved model, optimizer, counter and RNG value exactly."""
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def loss_checks():
    """Verify year units, individual-member semantics and boundary derivatives."""
    f = torch.tensor([-20., -1., 0., 1., 1000.], dtype=torch.float64, requires_grad=True)
    actual = driver.inverse_years(f)
    expected = torch.tensor([21 * np.exp(-20) - 1, 21 / np.e - 1, 20., 41., 21020.], dtype=torch.float64)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    actual.sum().backward()
    assert f.grad[2] == 21 and bool(torch.isfinite(f.grad).all())
    for loss, expected in [('year_mae', 10.), ('year_huber3', 25.5)]:
        p = torch.zeros((2, 8), requires_grad=True)
        value = driver.member_loss(p, torch.full((2,), 10.), 0., 1., loss)
        assert abs(float(value.detach()) - expected) < 1e-6
        value.backward()
        assert bool((p.grad > 0).all()) and bool(torch.isfinite(p.grad).all())
        different = torch.linspace(-.5, .5, 8)[None, :].repeat(2, 1)
        assert driver.member_loss(different, torch.full((2,), 20.), 0., 1., loss) > 0
    for bad in [float('-inf'), float('nan')]:
        try:
            driver.inverse_years(torch.tensor([bad]))
            raise RuntimeError('Nonfinite input accepted')
        except AssertionError:
            pass
    print('Raw-year hand losses, individual-member loss, finite inverse and boundary derivative PASS', flush=True)


def cuda_recovery():
    """Use official PLE/TabM and both losses at intermediate/final checkpoints."""
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.manual_seed(191)
    c = dict(x_fit=torch.randn(96, 128), x_va=torch.randn(24, 128),
             age_fit=torch.linspace(1., 80., 96), mean=.5, sd=.7,
             age_va=np.linspace(2., 75., 24), cohorts_va=np.repeat(['a', 'b'], 12))
    bins = driver.embedding.embeddings.compute_bins(c['x_fit'], n_bins=16)
    with tempfile.TemporaryDirectory(prefix='ri18f-cuda-recovery-') as directory:
        root = Path(directory)
        for loss in driver.LOSSES:
            cfg = dict(id=loss, kind='tabm', embedding='ple8', width=128, k=8, lr=.001,
                       wd=.0001, loss=loss, epochs=3, patience=40, input_sha256='synthetic')
            full = root / (loss + '_full')
            assert driver.fit(c, cfg, bins, full, 192, root / 'STOP')
            expected = torch.load(full / 'last.pt', weights_only=True, map_location='cpu')
            replay_cache = dict(c, x_sc=c['x_va'].clone(), age_sc=c['age_va'], cohorts_sc=c['cohorts_va'])
            reconstructed = auditor.member(replay_cache, bins, full, cfg, 192)
            np.testing.assert_array_equal(reconstructed['va'], reconstructed['sc'])
            for boundary in [0, 2]:
                folder = root / (loss + '_resume' + str(boundary))
                def interrupt(state):
                    """Crash only after the selected complete atomic checkpoint."""
                    if state['epoch'] == boundary:
                        raise InterruptedError('synthetic epoch interruption')
                try:
                    driver.fit(c, cfg, bins, folder, 192, root / 'STOP', hook=interrupt)
                    raise RuntimeError('Expected interruption')
                except InterruptedError:
                    pass
                assert not (folder / 'done.pt').exists()
                assert driver.fit(c, cfg, bins, folder, 192, root / 'STOP')
                actual = torch.load(folder / 'last.pt', weights_only=True, map_location='cpu')
                assert same(actual, expected)
                (folder / 'best.pt').unlink()
                (folder / 'done.pt').unlink()
                assert driver.fit(c, cfg, bins, folder, 192, root / 'STOP')
                best = torch.load(folder / 'best.pt', weights_only=True, map_location='cpu')
                assert best['epoch'] == actual['best_epoch'] and same(best['model'], actual['best_model'])
                try:
                    driver.fit(c, dict(cfg, input_sha256='changed'), bins, folder, 192, root / 'STOP')
                    raise RuntimeError('Input drift accepted')
                except AssertionError:
                    pass
            print(loss + ': actual CUDA full-state recovery, independent member replay, safe RNG serialization and final publication PASS', flush=True)
    print('CUDA peak allocated bytes=' + str(torch.cuda.max_memory_allocated()), flush=True)


def fixture(root):
    """Make small typed caches/bins and a frozen-parent export for orchestration."""
    unit = root / 's0_f0'
    unit.mkdir()
    ages = np.linspace(1, 80, 32).astype(np.float32)
    samples = pd.DataFrame(dict(Age=np.r_[ages, np.full(6, 20.), np.full(7, 32.6)]))
    x = torch.linspace(-2., 2., 32 * 4).reshape(32, 4)
    c = dict(x_fit=x, y_fit=torch.tensor(driver.horvath_transform(ages, 20.)), mean=.5, sd=.7,
             x_va=torch.full((6, 4), -.5 / .7), x_sc=torch.full((7, 4), (.6 - .5) / .7),
             age_va=np.full(6, 20.), age_sc=np.full(7, 32.6),
             cohorts_va=np.repeat(['v0', 'v1'], 3), cohorts_sc=np.repeat('s', 7),
             enet_va=np.zeros(6), enet_sc=np.full(7, .6),
             rows=dict(fit=np.arange(32), va=np.arange(32, 38), sc=np.arange(38, 45)))
    bins = driver.embedding.embeddings.compute_bins(x, n_bins=16)
    paths = []
    for group in driver.ROTATION_VAL_GROUPS:
        cache, bp = driver.locations(unit, group)
        cache.parent.mkdir(exist_ok=True)
        bp.parent.mkdir(exist_ok=True)
        torch.save(c, cache)
        torch.save(bins, bp)
        paths.extend([cache, bp])
    torch.save(dict(HuberMLP=np.full(7, .9)), unit / 'ri16_predictions.pt')
    driver.write_json(dict(passed=True), unit / 'ri16_replay_audit.json')
    paths.extend([unit / 'ri16_predictions.pt', unit / 'ri16_replay_audit.json'])
    registration = dict(inputs={str(p.relative_to(root)): driver.sha(p) for p in paths})
    return unit, samples, registration


def publication_checks():
    """Require all60 fits and all validation choices before scoring-age evaluation."""
    with tempfile.TemporaryDirectory(prefix='ri18f-orchestration-') as directory:
        root = Path(directory)
        unit, samples, registration = fixture(root)
        counter = dict(fits=0, scores=0, val=0, incomplete=False)
        original = driver.fit, driver.predict, driver.embedding.make_embedded, driver.metrics
        class Model:
            """Minimal inference carrier; actual CUDA optimization is tested separately."""
            def cuda(self):
                """Use no CUDA resource for the publication fixture."""
                return self
            def load_state_dict(self, state):
                """Retain the fixture prediction offset."""
                self.offset = state['offset']
        def fit(c, cfg, bins, folder, seed, stop, hook=None):
            """Simulate exactly one successful fit without access to scoring fields."""
            assert set(c) == {'x_fit', 'mean', 'sd', 'x_va', 'age_va', 'cohorts_va', 'age_fit'}
            counter['fits'] += 1
            if counter['incomplete'] and counter['fits'] == 60:
                return False
            folder.mkdir(parents=True, exist_ok=True)
            rotation, rep = divmod(seed - 82000, 100000)
            offset = .1 + .02 * rotation + .01 * rep + (.1 if cfg['lr'] == .0003 else 0)
            for name in ['best.pt', 'last.pt', 'done.pt']:
                torch.save(dict(cfg=cfg, seed=seed, model=dict(offset=offset)), folder / name)
            return True
        def metric(pred, cache, role):
            """Reject any scoring metric until every registered fit has finished."""
            if role == 'sc':
                assert counter['fits'] == 60 and counter['val'] == 162
                counter['scores'] += 1
            else:
                counter['val'] += 1
            return original[3](pred, cache, role)
        driver.fit = fit
        driver.predict = lambda model, x: x[:, 0].numpy() + model.offset
        driver.embedding.make_embedded = lambda *args: Model()
        driver.metrics = metric
        try:
            driver.run_unit(unit, samples, registration, root / 'STOP')
            assert counter['fits'] == 60 and counter['scores'] == 8
            exports = driver.load_cache(unit / 'ri18f_predictions.pt')
            for loss in driver.LOSSES:
                np.testing.assert_allclose(exports[loss], .705, atol=1e-6)
                np.testing.assert_allclose(exports[loss + '_rotation0'], .677, atol=1e-6)
                np.testing.assert_array_equal(exports[loss + '_EN_rotation_mix'], np.full(7, .6))
                np.testing.assert_allclose(exports[loss + '_fixed_half_HuberMLP'], (.9 + .705) / 2, atol=1e-6)
            assert json.loads((unit / 'ri18f_selection.json').read_text())['zero_weight_bitwise_parent']
            member = auditor.member
            def replay_member(c, bins, folder, expected_cfg, seed):
                """Use fixture model snapshots; actual member replay was tested on CUDA."""
                saved = torch.load(folder / 'best.pt', weights_only=True, map_location='cpu')
                assert saved['cfg'] == expected_cfg and saved['seed'] == seed
                return {r: (c['x_' + r][:, 0].numpy() + saved['model']['offset']) * c['sd'] + c['mean']
                        for r in ['va', 'sc']}
            auditor.member = replay_member
            try:
                report = auditor.replay(unit, root, samples, registration)
                assert report['passed'] and report['members'] == 60
            finally:
                auditor.member = member
            for name in ['ri18f_results.json', 'ri18f_predictions.pt', 'ri18f_selection.json']:
                (unit / name).unlink()
            counter.update(fits=0, scores=0, val=0, incomplete=True)
            driver.run_unit(unit, samples, registration, root / 'STOP')
            assert counter['fits'] == 60 and counter['scores'] == 0
            assert not (unit / 'ri18f_results.json').exists()
            counter.update(fits=0, val=0, incomplete=False)
            with (unit / 'prepared.pt').open('ab') as f:
                f.write(b'changed')
            try:
                driver.run_unit(unit, samples, registration, root / 'STOP')
                raise RuntimeError('Cache drift accepted')
            except AssertionError:
                assert counter['fits'] == 0
        finally:
            driver.fit, driver.predict, driver.embedding.make_embedded, driver.metrics = original
    print('All60-before-score, validation gates, five-rotation aggregation, frozen-parent off identity, last-fit and input guards PASS', flush=True)


def slot_checks():
    """A completed predecessor must release its assigned process before CUDA starts."""
    from types import SimpleNamespace
    run = Path('synthetic-run')
    original = driver.psutil.process_iter
    process = SimpleNamespace(info=dict(name='python.exe', cmdline=['python', 'scripts/ri05e_year_loss_zr.py',
                    '--run', str(run), '--shard-index', '0']))
    try:
        driver.psutil.process_iter = lambda *args: iter([process])
        assert not driver.slot_released(run, 0) and driver.slot_released(run, 1)
        driver.psutil.process_iter = lambda *args: iter([])
        assert driver.slot_released(run, 0)
    finally:
        driver.psutil.process_iter = original
    print('Assigned predecessor process-retirement gate PASS', flush=True)


def main():
    """Validate math and boundaries before any real RI18F fit is allowed."""
    loss_checks()
    cuda_recovery()
    publication_checks()
    slot_checks()


if __name__ == '__main__':
    main()

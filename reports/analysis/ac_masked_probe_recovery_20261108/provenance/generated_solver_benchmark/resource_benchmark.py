"""Generated-only, four-CPU, wall-bounded reconstruction solver benchmark.

No project inputs, ages, GPU, model-source edits or package installation.
The controller kills its own isolated worker at the fixed wall deadline.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time

RIDGE_GRID = (.001, .03, 1., 30.)
EN_FRACTIONS = (.9, .5, .1, .01)
TOL = 1e-8
MAX_ITER = 10000
SEED = 913701


def put(path, data):
    with Path(path).open('x') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write('\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def worker(args):
    started = time.perf_counter()
    available = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, available[:4])
    import warnings
    import numpy as np
    import scipy
    import scipy.linalg as la
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import ElasticNet
    from threadpoolctl import threadpool_info, threadpool_limits

    def emit(value):
        with (args.out / 'events.jsonl').open('a') as handle:
            handle.write(json.dumps(value, allow_nan=False) + '\n')
            handle.flush()

    def generate(n, p, targets, missing, seed):
        rng = np.random.Generator(np.random.PCG64(seed))
        groups = max(4, min(40, p // 4))
        latent = rng.normal(size=(n, groups))
        x = .5 + .2 * np.tanh(.85 * latent[:, np.arange(p) % groups] + .5 * rng.normal(size=(n, p)))
        y = .5 + .17 * np.tanh(.8 * latent[:, np.arange(targets) % groups] + .35 * rng.normal(size=(n, targets)))
        x[rng.random(x.shape) < missing] = np.nan
        y[rng.random(y.shape) < missing] = np.nan
        counts = np.isfinite(x).sum(axis=0)
        assert (counts > 0).all()
        means = np.nansum(x, axis=0) / counts
        scales = np.sqrt(np.nansum((x - means) ** 2, axis=0) / counts)
        assert (scales >= 1e-6).all()
        natural_missing = ~np.isfinite(x)
        x[natural_missing] = np.broadcast_to(means, x.shape)[natural_missing]
        x -= means
        x /= scales
        assert (x[natural_missing] == 0).all() and np.isfinite(x).all()
        return np.asfortranarray(x), y, {'predictor_missing_entries': int(natural_missing.sum()),
            'target_missing_entries': int((~np.isfinite(y)).sum()), 'n': n, 'p': p, 'targets': targets,
            'predictor_missing_fraction': float(natural_missing.mean()), 'target_missing_fraction': float((~np.isfinite(y)).mean()),
            'design': 'bounded beta values from40 shared latent blocks (fewer in small check) plus independent noise; fitting observed predictor means/SDs, mean filling'}

    def target_design(x, raw_y, gram, column_sum):
        observed = np.isfinite(raw_y)
        missing_x = x[~observed]
        n = int(observed.sum())
        xmean = (column_sum - missing_x.sum(axis=0)) / n
        g = np.array(gram, copy=True, order='C')
        if len(missing_x):
            g -= missing_x.T @ missing_x
        g -= n * np.outer(xmean, xmean)
        xc = np.array(x[observed], order='F', copy=True)
        xc -= xmean
        target_mean = float(raw_y[observed].mean())
        target_sd = float(np.sqrt(np.mean((raw_y[observed] - target_mean) ** 2)))
        assert target_sd > 0
        z = (raw_y[observed] - target_mean) / target_sd
        zmean = float(z.mean())
        yc = np.ascontiguousarray(z - zmean)
        cross = xc.T @ yc / n
        alpha_max = float(np.max(np.abs(cross)) / .5)
        assert np.isfinite(g).all() and np.isfinite(yc).all() and alpha_max > 0
        return xc, yc, g, cross, {'n_observed_target': n, 'n_missing_target': int((~observed).sum()),
            'target_mean_beta': target_mean, 'target_sd_beta': target_sd, 'target_center_standardized': zmean,
            'alpha_max': alpha_max, 'target_scale': 'observed-fitting standardized target; beta inverse is mean+SD*prediction',
            'observed_rows_sha256': hashlib.sha256(np.flatnonzero(observed).astype(np.int64).tobytes()).hexdigest()}

    def certificate(xc, yc, coef, lam, family, gap=None, iterations=None):
        residual = xc @ coef - yc
        gradient = xc.T @ residual / len(yc)
        if family == 'ridge':
            penalty = lam * np.dot(coef, coef) / 2
            kkt = float(np.max(np.abs(gradient + lam * coef)))
            tolerance = 1e-8
        else:
            penalty = lam * (.5 * np.abs(coef).sum() + .25 * np.dot(coef, coef))
            smooth = gradient + .5 * lam * coef
            active = coef != 0
            violations = np.where(active, np.abs(smooth + .5 * lam * np.sign(coef)), np.maximum(np.abs(smooth) - .5 * lam, 0))
            kkt = float(violations.max())
            tolerance = 1e-6
        objective = float(np.dot(residual, residual) / (2 * len(yc)) + penalty)
        intercept_gradient = float(abs(residual.mean()))
        gap_tolerance = float(TOL * np.mean(yc ** 2) * 1.01 + 1e-12)
        valid = bool(np.isfinite(coef).all() and np.isfinite(objective) and objective >= 0
                     and kkt <= tolerance and intercept_gradient <= 1e-10
                     and (gap is None or np.isfinite(gap) and -1e-12 <= gap <= gap_tolerance))
        return {'valid': valid, 'objective': objective, 'kkt_inf': kkt, 'kkt_tolerance': tolerance,
                'intercept_gradient_abs': intercept_gradient, 'intercept_tolerance': 1e-10,
                'dual_gap_normalized': gap, 'dual_gap_tolerance': None if gap is None else gap_tolerance,
                'iterations': iterations, 'nonzero_coefficients': int(np.count_nonzero(coef)), 'finite_coefficients': bool(np.isfinite(coef).all())}

    def ridge_fit(xc, yc, gram, cross, lam):
        system = np.array(gram / len(yc), order='F', copy=True)
        system.flat[::system.shape[0] + 1] += lam
        factor = la.cho_factor(system, lower=True, overwrite_a=True, check_finite=False)
        return la.cho_solve(factor, cross, check_finite=False)

    with threadpool_limits(limits=4):
        settings = {'generated_only': True, 'source_sha256': sha(__file__), 'seed': SEED,
                    'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
                    'cpu_affinity': sorted(os.sched_getaffinity(0)), 'threadpools': threadpool_info(),
                    'ridge_grid': list(RIDGE_GRID), 'enet_alpha_max_fractions': list(EN_FRACTIONS),
                    'enet_l1_ratio': .5, 'enet_tol': TOL, 'enet_max_iter': MAX_ITER, 'enet_selection': 'cyclic',
                    'enet_warm_start': True, 'enet_precompute': 'target-observed-row centered Gram, unnormalized for sklearn',
                    'intercept': 'unpenalized via target-specific observed-row centering',
                    'ridge_objective': '||yc-Xc*b||^2/(2*n_observed)+lambda*||b||^2/2',
                    'enet_objective': '||yc-Xc*b||^2/(2*n_observed)+lambda*(.5*||b||1+.25*||b||^2)',
                    'alpha_max': 'max(abs(Xc.T@yc))/(n_observed*.5)', 'target_standardization': True}
        put(args.out / 'settings.json', settings)
        # Small generated mathematics check must pass before resource-sized work.
        x, y, _ = generate(128, 24, 2, .03, SEED - 1)
        gram, column_sum = x.T @ x, x.sum(axis=0)
        checks = []
        for target in range(2):
            xc, yc, g, cross, info = target_design(x, y[:, target], gram, column_sum)
            assert np.allclose(g, xc.T @ xc, rtol=1e-12, atol=1e-10)
            for lam in RIDGE_GRID:
                coef = ridge_fit(xc, yc, g, cross, lam)
                augmented = np.vstack((xc / np.sqrt(len(yc)), np.sqrt(lam) * np.eye(xc.shape[1])))
                rhs = np.concatenate((yc / np.sqrt(len(yc)), np.zeros(xc.shape[1])))
                independent = np.linalg.lstsq(augmented, rhs, rcond=None)[0]
                assert np.allclose(coef, independent, rtol=1e-10, atol=1e-11)
                result = certificate(xc, yc, coef, lam, 'ridge'); assert result['valid']
                checks.append({'target': target, 'family': 'ridge', 'lambda': lam, **result})
            model = ElasticNet(alpha=1, l1_ratio=.5, fit_intercept=False, precompute=g, copy_X=False,
                               warm_start=True, selection='cyclic', tol=TOL, max_iter=MAX_ITER)
            for fraction in EN_FRACTIONS:
                lam = fraction * info['alpha_max']; model.set_params(alpha=lam)
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    model.fit(xc, yc)
                result = certificate(xc, yc, model.coef_, lam, 'enet', float(model.dual_gap_), int(model.n_iter_))
                assert result['valid']; checks.append({'target': target, 'family': 'enet', 'fraction': fraction, **result})
            cold = ElasticNet(alpha=EN_FRACTIONS[-1] * info['alpha_max'], l1_ratio=.5, fit_intercept=False,
                              precompute=g, copy_X=False, tol=TOL, max_iter=MAX_ITER, selection='cyclic').fit(xc, yc)
            assert np.allclose(cold.coef_, model.coef_, rtol=1e-5, atol=1e-6)
        put(args.out / 'small_correctness.json', {'valid': True, 'generated_only': True, 'cases': checks,
            'ridge_matches_augmented_lstsq': True, 'target_observed_Gram_matches_direct': True, 'enet_warm_cold_agree': True})
        emit({'stage': 'small_correctness', 'valid': True, 'elapsed_seconds': time.perf_counter() - started})
        data_started = time.perf_counter()
        x, y, data_info = generate(4051, 1800, 8, .001, SEED)
        preparation_seconds = time.perf_counter() - data_started
        gram_started = time.perf_counter()
        gram, column_sum = np.ascontiguousarray(x.T @ x), x.sum(axis=0)
        gram_seconds = time.perf_counter() - gram_started
        put(args.out / 'generated_design.json', {**data_info, 'generation_and_observed_normalization_seconds': preparation_seconds,
             'shared_Gram_seconds': gram_seconds, 'design_bytes': x.nbytes, 'Gram_bytes': gram.nbytes})
        records, tasks, coefficients = [], [], {}
        complete = True
        for target in range(8):
            if time.perf_counter() - started > args.max_seconds - 3:
                complete = False; break
            target_started = time.perf_counter()
            xc, yc, g, cross, info = target_design(x, y[:, target], gram, column_sum)
            target_prep_seconds = time.perf_counter() - target_started
            for index, lam in enumerate(RIDGE_GRID):
                tick = time.perf_counter(); coef = ridge_fit(xc, yc, g, cross, lam); solve_seconds = time.perf_counter() - tick
                tick = time.perf_counter(); cert = certificate(xc, yc, coef, lam, 'ridge'); check_seconds = time.perf_counter() - tick
                record = {'target': target, 'family': 'ridge', 'candidate': index, 'lambda': lam,
                          'solve_seconds': solve_seconds, 'certificate_seconds': check_seconds, **info, **cert}
                emit({'stage': 'candidate', **record}); records.append(record)
                assert cert['valid'], 'ridge numerical certificate failed'
                coefficients[f't{target}__ridge_{index}'] = coef.copy()
            model = ElasticNet(alpha=1, l1_ratio=.5, fit_intercept=False, precompute=g, copy_X=False,
                               warm_start=True, selection='cyclic', tol=TOL, max_iter=MAX_ITER)
            for index, fraction in enumerate(EN_FRACTIONS):
                lam = fraction * info['alpha_max']; model.set_params(alpha=lam)
                tick = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter('error', ConvergenceWarning)
                    model.fit(xc, yc)
                solve_seconds = time.perf_counter() - tick
                tick = time.perf_counter()
                cert = certificate(xc, yc, model.coef_, lam, 'enet', float(model.dual_gap_), int(model.n_iter_))
                check_seconds = time.perf_counter() - tick
                record = {'target': target, 'family': 'enet', 'candidate': index, 'fraction': fraction, 'lambda': lam,
                          'solve_seconds': solve_seconds, 'certificate_seconds': check_seconds, **info, **cert}
                emit({'stage': 'candidate', **record}); records.append(record)
                assert cert['valid'], 'ElasticNet numerical certificate failed'
                coefficients[f't{target}__enet_{index}'] = model.coef_.copy()
            task = {'target': target, 'target_preparation_seconds': target_prep_seconds,
                    'elapsed_seconds': time.perf_counter() - target_started, **info}
            emit({'stage': 'target_complete', **task}); tasks.append(task)
        with (args.out / 'coefficients.npz').open('xb') as handle:
            np.savez_compressed(handle, **coefficients)
        report = {'generated_only': True, 'complete': complete and len(tasks) == 8, 'targets_completed': len(tasks),
                  'candidate_fits_completed': len(records), 'all_completed_solutions_certified': all(row['valid'] for row in records),
                  'elapsed_seconds': time.perf_counter() - started, 'CPU_seconds': time.process_time(),
                  'peak_process_rss_bytes': int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024),
                  'shared_Gram_seconds': gram_seconds, 'generation_and_normalization_seconds': preparation_seconds,
                  'tasks': tasks, 'candidate_records': records, 'source_sha256': sha(__file__)}
        if tasks:
            times = np.asarray([task['elapsed_seconds'] for task in tasks])
            report['target_time_summary'] = {key: float(value) for key, value in
                [('minimum', times.min()), ('median', np.median(times)), ('mean', times.mean()), ('maximum', times.max())]}
            report['linear_model_only_projections_seconds'] = {
                label: {bound: float(count * value + panels * gram_seconds) for bound, value in
                        [('observed_minimum', times.min()), ('observed_mean', times.mean()), ('observed_maximum', times.max())]}
                for label, count, panels in [('pilot_120_tasks_15_panels', 120, 15), ('full_expected2032_tasks_45_panels', 2032, 45)]}
        report['extrapolation_limits'] = [
            'Synthetic fitting design and labels only; convergence, sparsity and conditioning can differ on project data.',
            'Target timings include centering/target-specific Gram downdates, both four-candidate paths and numerical certificates.',
            'Shared Gram construction is added once per prospective panel; synthetic generation/normalization is separately reported.',
            'Projections exclude actual input extraction/I/O, local graph construction/rewires, local ridge, PCA, held-query prediction, audit/export and scheduling contention.',
            'Full2032 is the draft expectation, not observed masked-support counts. No real target/mask counts were read.',
            'Host CPU and affinity are recorded; these timings are not a timing guarantee for a different machine.',
            'No performance-based scope choice or selection is made; no target count or lambda fraction promises exactly16 nonzero coefficients.']
        put(args.out / 'worker_report.json', report)


def controller(args):
    args.out = args.out.absolute()
    args.out.mkdir(parents=True, exist_ok=False)
    source_sha = sha(__file__)
    env = os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
        env[key] = '4'
    started = time.perf_counter()
    with (args.out / 'worker.stdout').open('x') as stdout, (args.out / 'worker.stderr').open('x') as stderr:
        process = subprocess.Popen([sys.executable, __file__, '--worker', '--out', str(args.out), '--max-seconds', str(args.max_seconds)],
                                   stdout=stdout, stderr=stderr, env=env, start_new_session=True)
        timed_out = False
        while process.poll() is None:
            remaining = args.max_seconds - (time.perf_counter() - started)
            if remaining <= 0:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL); process.wait(timeout=2)
                break
            try:
                process.wait(timeout=min(1, remaining))
            except subprocess.TimeoutExpired:
                pass
    report_path = args.out / 'worker_report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    result = {'generated_only': True, 'state': 'completed' if process.returncode == 0 and report.get('complete') else 'bounded_partial' if timed_out or process.returncode == 0 else 'failed',
              'returncode': process.returncode, 'timed_out': timed_out, 'wall_limit_seconds': args.max_seconds,
              'elapsed_seconds': time.perf_counter() - started, 'source_sha256': source_sha,
              'source_unchanged': source_sha == sha(__file__), 'out': str(args.out),
              'child_peak_rss_bytes': int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024),
              'artifact_sha256': {path.name: sha(path) for path in args.out.iterdir() if path.is_file()}}
    put(args.out / 'controller.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--max-seconds', type=float, default=120)
    parser.add_argument('--worker', action='store_true')
    options = parser.parse_args()
    if not 1 <= options.max_seconds <= 120:
        raise ValueError('wall budget must be within1..120 seconds')
    if options.worker:
        worker(options)
    else:
        controller(options)

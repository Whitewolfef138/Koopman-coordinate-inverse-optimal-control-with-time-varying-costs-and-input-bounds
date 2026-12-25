"""Reconstruct selected fits and score costs independently of forward success.

From the package root, run python archive_fits.py. The original seed
splits, archived hyperparameter selections and model-fitting routines are
used without running a learned controller. The archived results are only
read for selections and cross-checks, never as the source of a score.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
            'MKL_NUM_THREADS'):
    os.environ.setdefault(var, '1')

import numpy as np

from koopman_revision import experiment as exp, fernandez, jabbari, proposed
from koopman_revision.systems import SYSTEMS, phase_matrices


def rows(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def save(path, d):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.partial.npz')
    np.savez_compressed(tmp, **d)
    tmp.replace(path)


def prepare(task):
    seed, key, source, _ = task
    src = source / f'seed-{seed}' / key
    system = SYSTEMS[key]
    start = perf_counter()
    data = exp.generate(system, seed)
    train = data.split['train']
    x, u = data.measured_states[train], data.measured_controls[train]
    selected = {row['method']: row for row in rows(src / 'fit.csv') if row['selected'] == 'True'}
    params = selected[exp.MANIFOLD]
    ridge = float(params.get('model_ridge') or 1e-5)
    A, B, _ = proposed.fit_dynamics(system.lift, x, u, system.state_noise,
                                    system.input_noise, system.bounds, ridge=ridge)
    with np.load(src / 'rollouts.npz') as rollouts:
        np.testing.assert_array_equal(data.split['test'], rollouts['test_cases'])
    err = exp.physical_prediction_nrmse(system, data, A, B)
    ref = float(params['test_expert_one_step_nrmse'])
    delta = abs(err - ref)
    print(f'{seed} {key}: prediction {err:.9g} vs {ref:.9g}, diff {delta:.3g}, '
          f'{perf_counter()-start:.1f} s', flush=True)
    return dict(A=A, B=B, states=data.states, controls=data.controls,
                measured_states=data.measured_states, measured_controls=data.measured_controls,
                **data.split, prediction_difference=delta)


LABELS = {
    'lifted': exp.LIFTED,
    'manifold': exp.MANIFOLD,
    'fernandez': exp.FERNANDEZ,
    'jabbari': exp.JABBARI,
    'constant': 'Constant cost',
    'stationarity': 'Stationarity weight 1',
    'uncertainty': 'Input uncertainty x3',
}


def refit(task):
    seed, key, source, out = task
    path = out / f'seed-{seed}' / f'{key}.npz'
    src = source / f'seed-{seed}' / key
    d = prepare(task)
    system = SYSTEMS[key]
    start = perf_counter()
    x, u = d['measured_states'][d['train']], d['measured_controls'][d['train']]
    selected = {row['method']: row for row in rows(src / 'fit.csv') if row['selected'] == 'True'}
    degree = len(system.coefficients) - 1
    variants = [('lifted', degree, 10.), ('manifold', degree, 10.)]
    if (src / 'ablation.csv').is_file():
        variants.extend([('constant', 0, 10.), ('stationarity', degree, 1.),
                         ('uncertainty', degree, 10.)])
    for name, deg, gamma in variants:
        manifold = name != 'lifted'
        best = selected[exp.MANIFOLD if manifold else exp.LIFTED]
        kwargs = exp._fit_kwargs(system, deg)
        kwargs['gamma'] = gamma
        A, B = d['A'], d['B']
        if name == 'uncertainty':
            A, B, _ = proposed.fit_dynamics(system.lift, x, u, system.state_noise,
                                             3 * system.input_noise, system.bounds)
            d['Au'], d['Bu'] = A, B
        coeff, diagnostics = proposed.fit_cost(
            system.lift, A, B, x, u, system.R, system.bounds, manifold=manifold,
            smooth=float(best['smooth']), ridge=float(best['ridge']), **kwargs,
        )
        d[name] = coeff
        d[name + '_status'] = diagnostics['ioc_status']
        d[name + '_objective'] = diagnostics['ioc_objective']
        if name in ('lifted', 'manifold'):
            delta = abs(float(best['ioc_objective']) - diagnostics['ioc_objective'])
            print(f'{seed} {key} {name}: {diagnostics["ioc_status"]}, '
                  f'inverse objective diff {delta:.3g}, {perf_counter()-start:.1f} s', flush=True)
    if system.input_diagonal is None:
        Af, Bf, C, Qf, _ = fernandez.fit(system.lift, x, u)
    else:
        L = np.linalg.cholesky(system.R)
        Af, Bv, C, Qf, _ = fernandez.fit(system.lift, x, u @ L)
        Bf = np.einsum('ji,ipq->jpq', L, Bv)
    d.update(Af=Af, Bf=Bf, C=C, fernandez=Qf[None])
    policy_seed = np.random.SeedSequence([seed, 113]).spawn(2)[0]
    Qj, Rj, _ = jabbari.fit(system, x, u, seed=policy_seed)
    lifted_Qj = np.zeros((1, system.lift.dimension, system.lift.dimension))
    # Same effort normalization as experiment.run, used for scoring only.
    scale = 1 if system.input_diagonal is None else np.trace(system.R) / np.trace(Rj)
    lifted_Qj[0, :system.n, :system.n] = Qj * scale
    d.update(Qj=Qj, Rj=Rj, jabbari=lifted_Qj, jabbari_scale=scale)
    save(path, d)
    print(f'{seed} {key}: archived all fits after {perf_counter()-start:.1f} s', flush=True)


def centered_values(states, matrices, target):
    """State-only quadratic profile over stages 0, ..., T-1."""
    return exp.state_cost(states, matrices) - np.einsum('i,kij,j->k', target, matrices, target)


def evaluate(task):
    seed, key, source, out = task
    path = out / f'seed-{seed}' / f'{key}.npz'
    src = source / f'seed-{seed}' / key
    with np.load(path) as arrays:
        d = dict(arrays)
    system = SYSTEMS[key]
    test = d['test']
    split_ids = np.concatenate([d[k] for k in ('train', 'validation', 'test')])
    np.testing.assert_array_equal(np.sort(split_ids), np.arange(len(d['states'])))
    if len(test) != 15:
        raise ValueError(f'{path} requires 15 distinct test trajectories')
    with np.load(src / 'rollouts.npz') as rollouts:
        np.testing.assert_array_equal(test, rollouts['test_cases'])
    Q = phase_matrices(system.coefficients, system.horizon)
    target = np.zeros(system.n)  # all simulator states are expressed relative to the goal
    scores = []
    for name in LABELS:
        if name in ('constant', 'stationarity', 'uncertainty') and not (src / 'ablation.csv').is_file():
            continue
        Qhat = phase_matrices(d[name], system.horizon)
        for case in test:
            states = d['states'][case]
            truth = centered_values(states, Q, target)
            estimate = centered_values(system.lift(states), Qhat, system.lift(target))
            norm = np.linalg.norm(truth)
            if norm == 0:
                raise ValueError(f'Zero reference norm for {key} {seed} {case}')
            value = np.linalg.norm(estimate - truth) / norm
            if not np.isfinite(value):
                raise ValueError(f'Invalid stage-value score for {key} {seed} {case}')
            scores.append(dict(system=key, seed=seed, method=LABELS[name],
                               case=case, stage_value_error=value))

    # Check every previously recorded match, including repeated OL/RH scores.
    # No execution-dependent conditions are used to define the new score.
    scored = {(r['method'], r['case']): r['stage_value_error'] for r in scores}
    historical = rows(src / 'scores.csv')
    if (src / 'ablation.csv').is_file():
        historical.extend(rows(src / 'ablation.csv'))
    aliases = {exp.ANNEALED: exp.LIFTED, 'Selected cubic': exp.MANIFOLD}
    differences = []
    for old in historical:
        method = aliases.get(old['method'], old['method'])
        if method == exp.CENTRAL or old['q_value_nrmse'] == '':
            continue
        previous = float(old['q_value_nrmse'])
        current = scored[method, int(old['case'])]
        differences.append(abs(previous - current))
    selected = {row['method']: row for row in rows(src / 'fit.csv') if row['selected'] == 'True'}
    objective_diff = max(abs(float(selected[LABELS[name]]['ioc_objective']) -
                             float(d[name + '_objective'])) for name in ('lifted', 'manifold'))
    data = exp.Demonstrations(d['states'], d['controls'], d['measured_states'],
                                d['measured_controls'], {k: d[k] for k in ('train', 'validation', 'test')})
    def prediction_diff(name, A, B, decoder=None):
        score = exp.physical_prediction_nrmse(system, data, A, B, decoder)
        return abs(score - float(selected[name]['test_expert_one_step_nrmse']))

    check = dict(system=key, seed=seed, n_test=len(test), archived_values=len(differences),
                 max_abs_value_difference=max(differences),
                 max_abs_inverse_objective_difference=objective_diff,
                 abs_predictor_nrmse_difference=prediction_diff(exp.LIFTED, d['A'], d['B']),
                 abs_fernandez_nrmse_difference=prediction_diff(exp.FERNANDEZ, d['Af'], d['Bf'], d['C']))
    return scores, check


def report(tasks, out):
    cases, checks = [], []
    for task in tasks:
        scores, check = evaluate(task)
        cases.extend(scores)
        checks.append(check)
    groups = {}
    for case in cases:
        key = case['system'], case['method']
        by_seed = groups.setdefault(key, {})
        by_seed.setdefault(case['seed'], []).append(case['stage_value_error'])
    summary = []
    for (key, method), by_seed in groups.items():
        means = {f'seed_{seed}': np.mean(by_seed[seed]) for seed in exp.SEEDS}
        values = list(means.values())
        summary.append(dict(system=key, method=method, **means, mean=np.mean(values),
                            sd=np.std(values, ddof=1), n=sum(map(len, by_seed.values()))))
    for filename, records in [('stage_value_cases', cases), ('stage_value_summary', summary),
                              ('reconstruction_checks', checks)]:
        exp._write_csv(out / f'{filename}.csv', records, list(records[0]))
    print('Maximum absolute difference against archived values:',
          max(row['max_abs_value_difference'] for row in checks), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--out', type=Path, default=Path('fits'))
    parser.add_argument('--score-only', action='store_true',
                        help='Use saved matrices and clean trajectories without refitting')
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    tasks = [(seed, key, args.results, args.out) for seed in exp.SEEDS for key in SYSTEMS]
    if not args.score_only:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(refit, tasks))
    report(tasks, args.out)


if __name__ == '__main__':
    main()

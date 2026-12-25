"""Numerical checks of the identities used in the journal revision."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest

from koopman_revision import experiment
from koopman_revision.control import rollout
from koopman_revision.systems import LINEAR_A, LINEAR_B, SYSTEMS, phase_matrices
from sensitivity import design


def test_linear_penalty_redistribution_changes_stages_but_preserves_the_sum():
    system = SYSTEMS["linear"]
    v = np.linalg.svd(LINEAR_B.T,full_matrices=True)[2][-1]
    t = np.arange(system.horizon+1)
    P = (t*(system.horizon-t))[:,None,None]*np.outer(v,v)
    delta = P[:-1]-LINEAR_A.T @ P[1:] @ LINEAR_A
    # Perturbed stage matrices still admit PSD cubic Bernstein coefficients.
    weights = phase_matrices(np.eye(4)[:,:,None],system.horizon)[...,0]
    coeff = np.linalg.lstsq(weights,delta.reshape(system.horizon,-1),rcond=None)[0].reshape(4,3,3)
    np.testing.assert_allclose(phase_matrices(coeff,system.horizon),delta,atol=1e-12)
    assert np.linalg.eigvalsh(system.coefficients+.0001*coeff).min()>0
    rng = np.random.default_rng(42)
    for start in system.starts(rng,5):
        x = rollout(system,start,rng.uniform(-.75,.75,(system.horizon,2)))
        changes = experiment.state_cost(x,delta)
        assert np.linalg.norm(changes)>1e-5
        assert abs(changes.sum()) < 1e-11


def test_flight_position_redistribution():
    system = SYSTEMS["drone"]
    rng = np.random.default_rng(387)
    x = rollout(system,system.starts(rng,1)[0],rng.uniform(-.01,.01,(system.horizon,4)))
    H = rng.standard_normal((3,3))
    H = H + H.T
    t = np.arange(system.horizon+1)
    P = (t*(system.horizon-t))[:,None,None]*H
    p,v = x[:-1,:3],x[:-1,3:6]
    q = p+system.dt*v
    changes = np.einsum("ti,tij,tj->t",p,P[:-1],p)-np.einsum("ti,tij,tj->t",q,P[1:],q)
    assert np.linalg.norm(changes)>1e-5
    assert abs(changes.sum()) < 1e-10


def test_physical_design_matches_input_gradient_and_unit_circle_null_direction():
    system = replace(SYSTEMS["mobile"],horizon=6)
    u = np.full((system.horizon,2),(.05,-.2))
    x0 = np.array([.3,-.4,.75])
    x = rollout(system,x0,u)
    D = design(system,x[None],u[None],None,None,"true")
    i,j = np.triu_indices(5)
    v = ((i==j) & (i>=3)).astype(float)
    np.testing.assert_allclose(D@np.tile(v,4),0,atol=1e-13)
    # Derivative in the first off-diagonal symmetric basis direction of block 0.
    w = np.linspace(1.,0.,system.horizon)**3
    def loss(a):
        state=rollout(system,x0,a.reshape(u.shape))[:-1]
        return w@(state[:,0]*state[:,1])/np.sqrt(2.)
    probes = np.eye(u.size)[:-2]*1e-6
    numerical = [(loss(u.ravel()+p)-loss(u.ravel()-p))/2e-6 for p in probes]
    np.testing.assert_allclose(numerical,D[:,1],atol=1e-9)


def test_failed_plan_does_not_remove_cost_score(monkeypatch):
    system = SYSTEMS["mobile"]
    x = np.ones((1,system.horizon+1,system.n))
    data = SimpleNamespace(states=x, split={"test":[0]})
    Q = phase_matrices(system.coefficients,system.horizon)
    Qhat = np.zeros((system.horizon,6,6))
    Qhat[:,:3,:3]=Q
    Qhat[:,3,3]=Qhat[:,4,4]=2
    def fail(*args,**kwargs):
        raise ValueError("simulated failure")
    monkeypatch.setattr(experiment,"execute",fail)
    rows,_,_ = experiment._test(system,data,"test",None,Q,Qhat)
    for row in rows:
        assert row["failure"] == "simulated failure"
        assert row["q_value_nrmse"] == pytest.approx(0.,abs=1e-14)
        assert "gap_pct" not in row

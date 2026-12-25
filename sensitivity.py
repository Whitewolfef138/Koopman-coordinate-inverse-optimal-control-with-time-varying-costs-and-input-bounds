"""Cost sensitivities, physical gradients and common-input tests for the journal paper.

Run from repository root after archive_fits.py. Only clean training trajectories
enter the three rank designs. All remaining diagnostics use held-out starts.
"""
from pathlib import Path
import argparse
import csv

import casadi as ca
import numpy as np
from scipy.linalg import svdvals

from koopman_revision.control import rollout
from koopman_revision.experiment import SEEDS
from koopman_revision.proposed import bernstein, _cost_family
from koopman_revision.systems import SYSTEMS, phase_matrices

OUT = Path("sensitivity")
NAMES = {"mobile": "Unicycle", "drone": "Quadrotor", "linear": "Linear", "bilinear": "Bilinear"}
COLORS = ("#222E39", "#24558a", "#b7471b")
STYLES = ("-", "--", "-.")


def write(name, rows):
    with (OUT/name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0].keys())
        out.writeheader()
        out.writerows(rows)


def exact_jac(system, x, u):
    """Vectorized CasADi derivative blocks, in physical coordinates."""
    a, b = ca.SX.sym("x", system.n), ca.SX.sym("u", system.m)
    h = system.step_function(a, b)
    fn = ca.Function("derivatives", [a, b], [ca.jacobian(h, a), ca.jacobian(h, b)])
    L = np.prod(u.shape[:2])
    F, G = fn.map(int(L))(x[:, :-1].reshape(-1,system.n).T, u.reshape(-1,system.m).T)
    return tuple(np.asarray(z).T.reshape(*u.shape[:2], -1, system.n).swapaxes(-1,-2)
                 for z in (F,G))


def design(system, x, u, A, B, mode):
    """Unweighted Jacobian of the interior reduced gradients w.r.t. coefficient entries.

    The basis is Frobenius orthonormal on each free coefficient block.
    Evaluate every map on the same recorded states (including refreshed lifts).
    """
    count,T,m = u.shape
    n = system.n
    active, basis = _cost_family(system.lift.dimension, system.lift.constant_index)
    if system.trace is not None:
        assert n == 2 and len(active) == 2
        basis = np.array([[[1.,0.],[0.,-1.]],[[0.,1.],[1.,0.]]])
    basis /= np.linalg.norm(basis,axis=(1,2))[:,None,None]
    weights = bernstein(np.linspace(0,1,T), len(system.coefficients)-1)
    z = system.lift(x[:,:-1])
    J = system.lift.jacobian(x[:,:-1])
    if mode == "true":
        F,G = exact_jac(system,x,u)
    else:
        F = A + np.einsum("ati,ijk->atjk",u,B)
        G = np.einsum("ijk,atk->atji",B,z)
        if mode == "physical":
            F,G = F[:,:,:n] @ J,G[:,:,:n]
    p = len(basis) * weights.shape[1]
    lam = np.zeros((count,F.shape[-1],p))
    D = np.empty((count,T,m,p))
    for k in reversed(range(T)):
        D[:,k] = G[:,k].swapaxes(-1,-2) @ lam
        qz = np.einsum("pij,aj->aip", basis,z[:,k][:,active])
        if mode == "lifted":
            forcing = np.zeros((*lam.shape[:2],len(basis)))
            forcing[:,active] = qz
        else:
            forcing = J[:,k][:,active].swapaxes(-1,-2) @ qz
        lam = (F[:,k].swapaxes(-1,-2) @ lam +
               (forcing[:,:,None,:] * weights[k,:,None]).reshape(count,-1,p))
    mask = np.abs(u) < np.array(system.bounds)-1e-9
    mask[:,-1] = False
    return D[mask]


def spectrum(system,data,seed):
    train = data['train']
    x,u = data["states"][train], data["controls"][train]
    out, values = [], []
    for mode in ("true","physical","lifted"):
        D = design(system,x,u,data["A"],data["B"],mode)
        s = svdvals(D,check_finite=True)
        rel = s/s[0]
        record = dict(system=system.key,seed=seed,model=mode)
        out.append(dict(**record,rows=len(D),columns=D.shape[1],sigma1=s[0],minimum=s[-1],
                        **{f"rank{t}":int(sum(rel>10.**(-t))) for t in (5,8,10,12)}))
        for i,v in enumerate(s):
            values.append(dict(**record,index=i+1,sigma=v,relative=rel[i]))
    return out,values


def common_input(system,data,seed):
    test = data['test']
    x,u,A,B = data["states"][test],data["controls"][test],data["A"],data["B"]
    n,T = system.n,system.horizon
    lift = system.lift
    _,true = exact_jac(system,x,u)
    G = np.einsum("ijk,atk->atji",B[:,:n],lift(x[:,:-1]))
    jac = np.linalg.norm(G-true)/np.linalg.norm(true)
    free = phys = lift(x[:,0])
    rows = []
    for k in range(T):
        F = A + np.einsum("ai,ijk->ajk",u[:,k],B)
        free = (F @ free[...,None])[...,0]
        phys = lift((F[:,:n] @ phys[...,None])[...,0])
        def mse(z):
            return np.mean(((z[:,:n]-x[:,k+1])/system.radius)**2)
        d = free-lift(free[:,:n])
        rows.append(dict(system=system.key,seed=seed,k=k+1,free=mse(free),physical=mse(phys),
                         defect=np.mean((d*d).sum(axis=1)),jacobian_relative=jac))
    return rows


def contrasts(system,data,seed):
    test = data["test"]
    x,u = data["states"][test], data["controls"][test]
    other = .8*u
    y = np.array([rollout(system,a[0],b) for a,b in zip(x,other)])
    def difference(x1,x2,coeff):
        q = phase_matrices(coeff,system.horizon)
        def val(s,c):
            return .5*(np.einsum("aki,kij,akj->a",s[:,:-1],q,s[:,:-1]) +
                       np.einsum("aki,ij,akj->a",c,system.R,c))
        return val(x2,other)-val(x1,u)
    truth = difference(x,y,system.coefficients)
    out = []
    for m in ("lifted","manifold"):
        pred = difference(system.lift(x),system.lift(y),data[m])
        for case,a,b in zip(test,truth,pred):
            out.append(dict(system=system.key, seed=seed, case=case, method=m, expert_delta=a,
                            fitted_delta=b, sign_match=int(np.sign(a)==np.sign(b))))
    return out


def figures(common,spectra):
    import matplotlib as mpl
    mpl.use("Agg")
    from matplotlib import pyplot as plt
    mpl.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.linewidth":.6,"lines.linewidth":1.55,
                         "xtick.major.size":2.5,"ytick.major.size":2.5,"legend.frameon":False})
    def save(fig,name):
        fig.savefig(OUT/(name+".pdf"),metadata={"CreationDate":None})
        plt.close(fig)
    fig,ax = plt.subplots(2,2,figsize=(6.3,2.95))
    fig.subplots_adjust(left=.117,right=.97,bottom=.18,top=.9,hspace=.29,wspace=.31)
    for i,key in enumerate(("mobile","drone")):
        T = SYSTEMS[key].horizon
        sub = [r for r in common if r["system"]==key]
        ax[0,i].set_title(NAMES[key],size=9,weight='bold',pad=4)
        for j,var in enumerate(("free","physical","defect")):
            val = np.array([r[var] for r in sub]).reshape(-1,T)
            a = ax[int(j==2),i]
            a.plot(np.arange(T+1),np.r_[0,np.sqrt(val.mean(axis=0))],
                   STYLES[(j+1)%3],color=COLORS[(j+1)%3],
                   label=["Free lift","Relifted","Free lift defect"][j])
        for a in ax[:,i]:
            a.grid(axis="y",alpha=.32,lw=.5)
            a.set_xlim(0,T)
            a.set_xticks(np.linspace(0,T,5))
            a.set_ylim(bottom=0)
        ax[0,i].tick_params(labelbottom=False)
        ax[1,i].set_xlabel("Prediction step",labelpad=2)
    ax[0,0].set_ylabel("State NRMSE")
    ax[1,0].set_ylabel("RMS defect")
    ax[0,1].legend(loc="upper left",borderaxespad=.12,handlelength=2.3,fontsize=7.5)
    save(fig,"closure")
    fig,ax = plt.subplots(2,3,figsize=(6.3,3.05),sharex=True)
    fig.subplots_adjust(left=.10,right=.975,bottom=.17,top=.815,hspace=.45,wspace=.38)
    for i,key in enumerate(("mobile","drone")):
        system = SYSTEMS[key]
        phase = np.linspace(0,1,system.horizon)
        with np.load(f"fits/seed-{SEEDS[0]}/{key}.npz") as d:
            for j,case in enumerate(d["test"][:3]):
                a = ax[i,j]
                state = d["states"][case,0]
                for h,(mode,label) in enumerate(zip(("expert","lifted","manifold"),
                                                     ("Expert","Free lift","Manifold-aware"))):
                    coeff = system.coefficients if not h else d[mode]
                    x = state if not h else system.lift(state)
                    goal = np.zeros_like(state) if not h else system.lift(np.zeros_like(state))
                    Q = phase_matrices(coeff,system.horizon)
                    def val(s):
                        return np.einsum("i,kij,j->k",s,Q,s)
                    a.plot(phase,val(x)-val(goal),STYLES[h],color=COLORS[h],label=label)
                a.set_title(f"{NAMES[key]}  ·  case {case}",fontsize=8,pad=3)
                a.grid(axis="y",alpha=.32,lw=.5)
                a.set_xlim(0,1)
                if i: a.set_xlabel("Task phase",labelpad=2)
                if j==0: a.set_ylabel("State cost")
    fig.legend(*ax[0,0].get_legend_handles_labels(),loc="upper center",ncol=3,fontsize=8)
    save(fig,"phase")
    fig,axes = plt.subplots(1,3,figsize=(6.3,1.98))
    fig.subplots_adjust(left=.114,right=.968,bottom=.245,top=.73,wspace=.20)
    for a,key in zip(axes,("linear","mobile","drone")):
        for i,mode in enumerate(("true","lifted","physical")):
            vals = [r['relative'] for r in spectra if r["system"]==key and r["model"]==mode]
            mid = np.median(np.array(vals).reshape(len(SEEDS),-1),axis=0)
            a.semilogy(np.arange(1,len(mid)+1),np.maximum(1e-17,mid),STYLES[i],color=COLORS[i],
                       label=("Simulator","Free lift","Manifold-aware")[i])
        a.set_xlim(1,len(mid))
        a.set_ylim(1e-17,2)
        a.set_yticks([1,1e-4,1e-8,1e-12,1e-16])
        a.axhline(1e-8,color=".4",lw=.7,ls=":")
        a.set_title(NAMES[key],size=8,weight="bold",pad=4)
        a.set_xlabel("Singular value index",labelpad=2)
        if key!="linear": a.tick_params(labelleft=False)
    axes[0].set_ylabel(r"$\sigma_j/\sigma_1$")
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=3,fontsize=8)
    save(fig,"spectra")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--plots-only",action="store_true")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    common,records,values,pairs = [],[],[],[]
    if args.plots_only:
        for name,rows,columns in (("spectra.csv",values,["relative"]),("common.csv",common,["free","physical","defect"])):
            with (OUT/name).open() as f:
                for r in csv.DictReader(f):
                    for c in columns:
                        r[c] = float(r[c])
                    rows.append(r)
    else:
        for seed in SEEDS:
            for key,system in SYSTEMS.items():
                with np.load(f"fits/seed-{seed}/{key}.npz") as data:
                    rr,ss = spectrum(system,data,seed)
                    records.extend(rr)
                    values.extend(ss)
                    common.extend(common_input(system,data,seed))
                    pairs.extend(contrasts(system,data,seed))
                    print(seed,key,[r["rank8"] for r in rr],flush=True)
        for name,rows in (("common",common),("ranks",records),("spectra",values),("pairs",pairs)):
            write(name+".csv",rows)
        summaries=[]
        for key in SYSTEMS:
            for method in ("lifted","manifold"):
                contrasts_by_seed=[]
                count=0
                for seed in SEEDS:
                    subset=[r for r in pairs if r["system"]==key and r["method"]==method and r["seed"]==seed]
                    ref=np.array([r["expert_delta"] for r in subset])
                    estimate=np.array([r["fitted_delta"] for r in subset])
                    count+=sum(r["sign_match"] for r in subset)
                    contrasts_by_seed.append(np.linalg.norm(estimate-ref)/np.linalg.norm(ref))
                summaries.append(dict(system=key,method=method,**dict(zip(map(str,SEEDS),contrasts_by_seed)),
                                      mean=np.mean(contrasts_by_seed),sd=np.std(contrasts_by_seed,ddof=1),
                                      same_sign=count))
        write("contrast_summary.csv",summaries)
    # The manuscript pools trajectories for Fig. 3 and averages seed NRMSEs for Table 4.
    aggregates = []
    for key in SYSTEMS:
        group = [r for r in common if r["system"] == key]
        record = dict(system=key)
        for field in ("free", "physical", "defect"):
            record[field + "_rms"] = np.sqrt(np.mean([r[field] for r in group]))
        record["mean_relative_jacobian_error"] = np.mean([float(r["jacobian_relative"]) for r in group])
        aggregates.append(record)
        print(record)
    write("common_summary.csv", aggregates)
    figures(common,values)
    # Retrospective comparison of a deployable rule using validation only.
    selections=[]
    for key in ("mobile","drone"):
        for seed in SEEDS:
            path=Path(f"results/seed-{seed}/{key}")
            with (path/"fit.csv").open() as f:
                fits=[r for r in csv.DictReader(f) if r["selected"]=="True" and
                      r["method"] in ("Proposed lifted","Proposed manifold")]
            choice=min(fits,key=lambda r:float(r["validation_control_rmse"]))
            with (path/"scores.csv").open() as f:
                scores=[r for r in csv.DictReader(f) if r["mode"]=="RH" and r["method"]==choice["method"]]
            assert len(scores)==15 and not any(r["failure"] for r in scores)
            selections.append(dict(system=key,seed=seed,method=choice["method"],
                                   validation=choice["validation_control_rmse"],
                                   gap=np.mean([float(r["gap_pct"]) for r in scores]),
                                   stationary=sum(float(r["stationary_fraction"])==1 for r in scores)))
        print(key,"validation-selected RH",np.mean([r["gap"] for r in selections if r["system"]==key]))
    write("validation_selection.csv",selections)

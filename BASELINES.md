# Baseline equations and applicability

## Fernandez-Ayala, Deka, and Dimarogonas

`koopman_revision/fernandez.py` implements Algorithm 1 and the state reconstruction in Remark 2 of v2. Every training transition contributes to the bilinear EDMDc fit. With current and successor lifts $Z,Z^+$ and $U_i$ denoting the row of samples for input channel $i$, the estimates are

$$
\Omega=\begin{bmatrix}Z\\ Z\odot (\mathbf{1}U_1)\\ \vdots\\ Z\odot (\mathbf{1}U_m)\end{bmatrix},\qquad
[A\ B_1\ \cdots\ B_m]=Z^+\Omega^\dagger,\qquad C=XZ^\dagger.
$$

The code applies the pseudoinverses through least-squares solves. For each demonstration, it sets $F_k=A+\sum_i u_{i,k}B_i$ and $G_k=[B_1z_k\ \cdots\ B_mz_k]$. It forms the linear least-squares design by substituting $\lambda_T=0$ and $\lambda_k=Qz_k+F_k^\top\lambda_{k+1}$ into $-u_k=G_k^\top\lambda_{k+1}$ for $k=0,\ldots,T-2$. This directly evaluates the costate recursion in Eqs. (26)–(27) and (32). Each off-diagonal parameter appears in both symmetric entries of $Q$. The fit uses the source's unit input penalty and returns the unconstrained least-squares solution, including its minimum eigenvalue and numerical rank. [Fernández-Ayala et al., Algorithm 1 and Remark 2](https://arxiv.org/html/2501.18318v2#S3.SS2)

For forward planning, Remark 2 uses $x_{k+1}=C F_k\theta(x_k)$ with a fresh lift at every prediction step. On the unicycle we set $R=LL^\top$ and fit with $v=L^\top u$, so the source's unit effort penalty is $\|v\|_2^2=u^\top Ru$. We map the fitted input matrices back to physical commands for planning. The benchmark uses the shared task horizons, command bounds, training split, and test cases. Algorithm 1 uses equality stationarity and a single constant $Q$ with zero terminal cost. At an active input bound, the corresponding first-order condition allows the derivative to have a nonzero sign. Active command bounds, time-varying expert weights, and noisy demonstration channels can produce a nonzero stationarity residual. Indefiniteness of the fitted matrix and the numerical rank of the design are relevant diagnostic outcomes on these data. [Fernández-Ayala et al., Secs. II–III](https://arxiv.org/html/2501.18318v2#S2)

The mobile simulation in Sec. IV-B uses the unicycle Euler update at $\Delta t=0.01$ s and the dictionary $[p_x,p_y,\psi,\cos\psi,\sin\psi,1]^\top$. The benchmark uses that update and dictionary with the earlier experiment's 0.10 s sampling period, 120 stages, wider initial-pose range and dense cubic expert penalty. Input limits come from the TurtleBot3 Burger specifications. [Fernández-Ayala et al., Sec. IV-B](https://arxiv.org/html/2501.18318v2#S4.SS2), [ROBOTIS](https://emanual.robotis.com/docs/en/platform/turtlebot3/features/)

## Jabbari Asl, Le, and Uchibe

The article appeared in *ISA Transactions*, vol. 169, pp. 101–111, Feb. 2026, DOI `10.1016/j.isatra.2025.12.018`. The publisher preview verifies a policy-gradient and HJB workflow for continuous-time input-affine systems, with separate model-free and known-input-dynamics variants. The publisher and author-institution pages provide the abstract and bibliographic data. The full journal equations could not be verified through those sources. [Publisher record](https://www.sciencedirect.com/science/article/abs/pii/S0019057825007104) · [Coauthor's institution](https://feee.tdtu.edu.vn/publications/2026/data-driven-inverse-optimal-control-continuous-time-nonlinear-systems)

The available v2 preprint lists Hamed Jabbari Asl and Eiji Uchibe. Its Eqs. (3), (6), and (8) require an infinite-horizon integral cost with stationary $Q(x)$ and the unconstrained policy $u=-R^{-1}g(x)^\top\nabla V(x)/2$. It estimates policy/value parameters first and fits a state penalty from a continuous-time integral HJB equation. The model-free variant uses learner interaction to initialize a forward RL problem. The partially model-free variant uses the known continuous-time input map $g$. The shared benchmark supplies a discrete finite-horizon, time-dependent objective with bounded actions. Its policy can depend on remaining time and can attain the input bounds. Both properties change the equations underlying the source inverse problem. [Jabbari Asl and Uchibe, v2 preprint, Secs. II–IV](https://arxiv.org/html/2503.09090v2#S2)

`koopman_revision/jabbari.py` implements a sampled-data transfer of the known-input-dynamics Algorithm 2 from the available preprint. It uses a quadratic stationary value function and state penalty in physical coordinates. The known input map is the sampled dynamics' input Jacobian divided by the sample period. This defines an Euler-consistent continuous-time surrogate for the abstract discrete systems. The policy step uses the stochastic update directions of Eqs. (15) and (25)–(26). For multiple inputs it estimates a symmetric positive-definite input penalty and normalizes its mean diagonal to one. For one input it fixes the penalty at one following Lemma 1.

The integral HJB stage in Eq. (20) uses one recorded transition per interval and a left rectangular rule. In physical coordinates it regresses

$$
\frac{V(x_k)-V(x_{k+1})}{\Delta t}-u_k^\top R u_k
$$

onto the quadratic stage cost $x_k^\top Q x_k$. The experiment records policy fit, rank, HJB residuals and positivity. A finite restart budget can leave an indefinite raw cost or a policy residual above the threshold. These outputs are flagged and passed to the common finite-horizon, known-plant forward optimizer as diagnostic transfers. Stage costs carry the common factor $1/2$, which preserves the control minimizer. This comparator has access to the input map when training and the discrete plant when planning. Its results describe sampled-data transfer under stationary-cost misspecification. [Jabbari Asl and Uchibe, Algorithm 2](https://arxiv.org/html/2503.09090v2#S4)

## Pak, Lee, and Kim

`koopman_revision/annealed.py` transfers the optimizer in Algorithm 1, Eqs. (5)–(6), of the September 2026 v1 preprint. In normalized input coordinates let $W$ be the nominal command sequence and $\mathcal{W}$ its feasible set. At each noise level $\sigma_j$, the planner draws independent Gaussian sequences $\varepsilon_i$, evaluates their bounded candidates $W_i=\Pi_{\mathcal W}(W+\sigma_j\varepsilon_i)$, and updates

$$
w_i=\frac{\exp[-(J(W_i)-J_{\min})/\alpha]}{\sum_l\exp[-(J(W_l)-J_{\min})/\alpha]},\qquad W\leftarrow\sum_iw_iW_i.
$$

The experiments use 256 candidates per stage, five geometric noise levels from $0.5$ to $0.03$, $\alpha=0.1$, and a fixed random seed. The first nominal sequence is zero. RH shifts the preceding plan as its warm start. The last command minimizes only its input effort, so it is set to zero. No gradient refinement follows the update. The reported first-order residual evaluates the returned sequence. [Pak et al., Sec. II-B and Algorithm 1](https://arxiv.org/html/2609.28920v1#S2.SS2)

The benchmark annealed planner and proposed lifted row have the same fitted model and time-dependent cost. Both encode the initial state once and propagate in lifted coordinates. The transfer uses the shared command limits and full OL or shrinking RH horizon. The source experiments use learned observables, 800 candidates per stage, fixed horizon, different temperatures and noise levels, and a task-dependent terminal penalty. The source drone accepts commanded body velocities and yaw rate. [Pak et al., Table I and Sec. IV-A](https://arxiv.org/html/2609.28920v1#S4.SS1)

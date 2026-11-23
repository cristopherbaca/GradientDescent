### The model
 
$$
y_i = \theta_0 + \theta_1 x_{i1} + \dots + \theta_k x_{ik} + \varepsilon_i = \mathbf{x}_i^\top\boldsymbol\theta + \varepsilon_i
\qquad\Longleftrightarrow\qquad
\mathbf{y} = X\boldsymbol\theta + \boldsymbol\varepsilon .
$$
 
The first column of $X$ is all ones, so $\theta_0$ is the **intercept**. Without it the fitted hyperplane would be forced through the origin.
 
The model must be linear in the **parameters**, not in the raw features. You can add $x^2$, $\log x$ or products of features and it is still a linear model. This is why adding rooms-per-household is legitimate.
 
---
 
## 3. Ordinary Least Squares
 
### 3.1 Goal
 
OLS picks the parameters that make the **sum of squared residuals** as small as possible. For a candidate $\mathbf{b}$, the residual of observation $i$ is $y_i-\mathbf{x}_i^\top\mathbf{b}$, the vertical distance between the point and the fitted hyperplane:
 
$$
S(\mathbf{b})=\sum_{i=1}^{n}\left(y_i-\mathbf{x}_i^\top\mathbf{b}\right)^2=(\mathbf{y}-X\mathbf{b})^\top(\mathbf{y}-X\mathbf{b})=\lVert \mathbf{y}-X\mathbf{b}\rVert_2^2 .
$$
 
$$
\hat{\boldsymbol\theta}=\arg\min_{\mathbf{b}}\; S(\mathbf{b}).
$$
 
Equivalently, $X\boldsymbol\theta=\mathbf{y}$ is an **overdetermined** system ($n\gg p$ equations) that has no exact solution, and OLS finds the "best approximate" one in the Euclidean-norm sense.
 
### 3.2 Derivation of the normal equations
 
Expand $S$:
 
$$
S(\mathbf{b})=\mathbf{y}^\top\mathbf{y}-2\,\mathbf{b}^\top X^\top\mathbf{y}+\mathbf{b}^\top X^\top X\,\mathbf{b}.
$$
 
Use the matrix-calculus rules $\nabla_{\mathbf b}(\mathbf{a}^\top\mathbf{b})=\mathbf{a}$ and $\nabla_{\mathbf b}(\mathbf{b}^\top A\mathbf{b})=2A\mathbf{b}$ for symmetric $A$:
 
$$
\nabla S(\mathbf{b})=-2X^\top\mathbf{y}+2X^\top X\,\mathbf{b}.
$$
 
Setting the gradient to zero gives the **normal equations**:
 
$$
\boxed{\,X^\top X\,\hat{\boldsymbol\theta}=X^\top\mathbf{y}\,}
\qquad\Longrightarrow\qquad
\boxed{\,\hat{\boldsymbol\theta}=(X^\top X)^{-1}X^\top\mathbf{y}\,}
$$
 
* $N=X^\top X$ ($p\times p$) is the **Gram matrix** (normal matrix).
* $X^\top\mathbf{y}$ is the moment matrix of the target with the regressors.
* $(X^\top X)^{-1}X^\top$ is the **Moore–Penrose pseudoinverse** $X^{+}$ of $X$ when $X$ has full column rank.
### 3.3 Why this is the global minimum (convexity)
 
The Hessian of $S$ is
 
$$
\nabla^2 S(\mathbf b)=2X^\top X .
$$
 
If the columns of $X$ are linearly independent, then for any $\mathbf v\neq 0$, $\mathbf v^\top X^\top X\mathbf v=\lVert X\mathbf v\rVert^2>0$. So the Hessian is **positive definite**, $S$ is strictly convex, and the stationary point found above is the **unique global minimum**. This convexity is also why gradient descent (Section 5) cannot get trapped in a bad local minimum here.
 
### 3.4 Geometric interpretation (projection)
 
The fitted values are
 
$$
\hat{\mathbf y}=X\hat{\boldsymbol\theta}=X(X^\top X)^{-1}X^\top\mathbf y=P\mathbf y,
\qquad P=X(X^\top X)^{-1}X^\top .
$$
 
* $P$ is the **projection (hat) matrix**; it "puts a hat on $\mathbf{y}$".
* $M=I_n-P$ is the **annihilator (residual-maker) matrix**, and the residuals are $\hat{\boldsymbol\varepsilon}=\mathbf y-\hat{\mathbf y}=M\mathbf y$.
* $P$ and $M$ are symmetric and idempotent ($P^2=P$, $M^2=M$), with $PX=X$ and $MX=0$.
The normal equations can be rewritten as
 
$$
X^\top(\mathbf y-X\hat{\boldsymbol\theta})=X^\top\hat{\boldsymbol\varepsilon}=\mathbf 0,
$$
 
which says that **the residual vector is orthogonal to every column of $X$**. So $\hat{\mathbf y}$ is the orthogonal projection of $\mathbf y$ onto the column space of $X$, and the residual is the shortest possible vector from $\mathbf y$ to that subspace. As a consequence, because $X$ has a column of ones, the residuals sum to zero.
 
### 3.5 Estimating the noise variance
 
The unknown error variance $\sigma^2$ is estimated with the degrees-of-freedom correction
 
$$
s^2=\frac{\hat{\boldsymbol\varepsilon}^\top\hat{\boldsymbol\varepsilon}}{n-p}=\frac{S(\hat{\boldsymbol\theta})}{n-p}.
$$
 
The maximum-likelihood estimate divides by $n$ instead. $s^2$ is unbiased, while the MLE is slightly biased but has a smaller mean squared error. $s=\sqrt{s^2}$ is the **standard error of the regression**.
 
### 3.6 Goodness of fit
 
With the total sum of squares $\mathrm{TSS}=\sum_i(y_i-\bar y)^2$ and the residual sum of squares $\mathrm{RSS}=S(\hat{\boldsymbol\theta})$:
 
$$
R^2=1-\frac{\mathrm{RSS}}{\mathrm{TSS}}=\frac{\text{explained variation}}{\text{total variation}}\in[0,1]
$$
 
This only has its usual meaning when $X$ contains the constant column. $R^2$ never decreases when you add a regressor, even a useless one, so the penalized version is used for comparing models:
 
$$
R^2_{\text{adj}}=1-\left(1-R^2\right)\frac{n-1}{n-p}.
$$
 
The notebook reports MSE $=\frac1n\mathrm{RSS}$ and $R^2$ on both train and test sets.
 
### 3.7 Assumptions and what they buy you
 
The *classical* linear model assumes:
 
| Assumption | Statement | Needed for |
|---|---|---|
| **Linearity** | $\mathbf y=X\boldsymbol\theta+\boldsymbol\varepsilon$ is correct (linear in $\boldsymbol\theta$) | unbiasedness |
| **Exogeneity** | $\mathbb E[\varepsilon_i\mid \mathbf x_i]=0$: regressors are uncorrelated with the errors | unbiasedness, consistency |
| **Homoscedasticity** | $\operatorname{Var}(\varepsilon_i\mid X)=\sigma^2$ (constant) | efficiency, valid standard errors |
| **No autocorrelation** | $\operatorname{Cov}(\varepsilon_i,\varepsilon_j)=0$ for $i\ne j$ | efficiency, valid standard errors |
| **No perfect multicollinearity** | $\operatorname{rank}(X)=p$, so $X^\top X$ is invertible | a unique solution exists |
| *(optional)* **Normal errors** | $\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\sigma^2 I_n)$ | exact finite-sample tests, MLE equivalence |
 
**Multicollinearity.** If one feature is an exact linear combination of the others (the same temperature in °C and °F, a duplicated column), $X^\top X$ is singular and the coefficients are not identifiable. Near-collinearity does not break consistency but inflates the standard errors. In this dataset, `total_rooms`, `total_bedrooms`, `population` and `households` are strongly correlated, so individual coefficients should be interpreted with care even when predictions are good.
 
### 3.8 Statistical properties
 
**Unbiasedness.** Substituting $\mathbf y=X\boldsymbol\theta+\boldsymbol\varepsilon$:
 
$$
\hat{\boldsymbol\theta}=\boldsymbol\theta+(X^\top X)^{-1}X^\top\boldsymbol\varepsilon
\quad\Rightarrow\quad
\mathbb E[\hat{\boldsymbol\theta}\mid X]=\boldsymbol\theta .
$$
 
**Covariance.** Under homoscedastic, uncorrelated errors:
 
$$
\operatorname{Var}(\hat{\boldsymbol\theta}\mid X)=\sigma^2(X^\top X)^{-1},
\qquad
\widehat{\operatorname{se}}(\hat\theta_j)=\sqrt{s^2\,[(X^\top X)^{-1}]_{jj}} .
$$
 
**Gauss–Markov theorem.** Under those assumptions (no normality needed), OLS is the **Best Linear Unbiased Estimator (BLUE)**. For any other linear unbiased estimator $\tilde{\boldsymbol\theta}$, the matrix $\operatorname{Var}(\tilde{\boldsymbol\theta})-\operatorname{Var}(\hat{\boldsymbol\theta})$ is non-negative definite. Note that this optimality holds only inside the class of *linear unbiased* estimators.
 
**Normal errors.** If $\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\sigma^2I)$ then
 
$$
\hat{\boldsymbol\theta}\sim\mathcal N\!\left(\boldsymbol\theta,\;\sigma^2(X^\top X)^{-1}\right),
\qquad
\frac{(n-p)\,s^2}{\sigma^2}\sim\chi^2_{n-p},
$$
 
and $\hat{\boldsymbol\theta}$ is independent of $s^2$ (the fact used to build t- and F-tests). In this case OLS reaches the Cramér–Rao bound, so it is optimal among *all* unbiased estimators, linear or not.
 
**Maximum likelihood.** With normal errors the log-likelihood is
 
$$
\ell(\boldsymbol\theta,\sigma^2)=-\frac n2\ln(2\pi\sigma^2)-\frac{1}{2\sigma^2}\lVert\mathbf y-X\boldsymbol\theta\rVert^2 .
$$
 
Maximizing over $\boldsymbol\theta$ is the same as minimizing $\lVert\mathbf y-X\boldsymbol\theta\rVert^2$, so **the MLE equals the OLS estimator**.
 
**Method-of-moments view.** OLS also solves the sample version of the moment conditions $\mathbb E[\mathbf x_i(y_i-\mathbf x_i^\top\boldsymbol\theta)]=\mathbf 0$ ("regressors are uncorrelated with the error"). There are exactly $p$ conditions for $p$ parameters.
 
**Large samples.** Without assuming normality, the central limit theorem gives consistency and asymptotic normality:
 
$$
\sqrt n\,(\hat{\boldsymbol\theta}-\boldsymbol\theta)\;\xrightarrow{d}\;\mathcal N\!\left(\mathbf 0,\;\sigma^2\,Q_{xx}^{-1}\right),\qquad Q_{xx}=\operatorname{plim}\tfrac1n X^\top X .
$$
 
An approximate $(1-\alpha)$ confidence interval for coefficient $j$ is
 
$$
\hat\theta_j\;\pm\;q_{1-\alpha/2}\;\widehat{\operatorname{se}}(\hat\theta_j),
$$
 
where $q$ is the standard-normal quantile.
 
### 3.9 Hypothesis tests
 
* **t-test** for one coefficient, $H_0:\theta_j=0$:
$$
t_j=\frac{\hat\theta_j}{\widehat{\operatorname{se}}(\hat\theta_j)}
$$
 
It follows a Student-$t$ distribution with $n-p$ degrees of freedom under normal errors, and is asymptotically normal otherwise.
 
* **F-test** for overall significance, $H_0:\theta_1=\dots=\theta_k=0$ (the model is no better than predicting the mean):
$$
F=\frac{(\mathrm{TSS}-\mathrm{RSS})/(p-1)}{\mathrm{RSS}/(n-p)}\;\sim\;F_{p-1,\,n-p}\quad\text{under }H_0\text{ and normality.}
$$
 
* The **Chow test** compares residual sums of squares of separate regressions on two subsamples against the pooled regression, to test whether the coefficients are the same in both.
* Model-selection criteria such as **AIC** and **BIC** (Schwarz) can compare alternative models; smaller is better.
 
### 3.10 Influence and leverage
 
The diagonal entries $h_j=\mathbf x_j^\top(X^\top X)^{-1}\mathbf x_j$ of the hat matrix $P$ are the **leverages**:
 
$$
0\le h_j\le 1,\qquad \sum_j h_j=p,\qquad\text{so on average } h_j\approx p/n .
$$
 
Observations with large $h_j$ have a strong pull on the fit. If you drop observation $j$, the coefficients change by
 
$$
\hat{\boldsymbol\theta}-\hat{\boldsymbol\theta}_{(j)}=\frac{(X^\top X)^{-1}\mathbf x_j\,\hat\varepsilon_j}{1-h_j},
$$
 
so high-leverage points deserve inspection since they may be errors or outliers.
 
### 3.11 Further results
 
* **Frisch–Waugh–Lovell theorem.** Split $X=[X_1\;X_2]$. The estimate of $\boldsymbol\theta_2$ (and the residuals) is identical to regressing $M_1\mathbf y$ on $M_1X_2$, where $M_1=I-X_1(X_1^\top X_1)^{-1}X_1^\top$. Example: a regression with an intercept equals the regression on de-meaned variables without the intercept.
* **Constrained least squares.** If the coefficients must satisfy linear restrictions $Q^\top\boldsymbol\theta=\mathbf c$, the constrained estimator has an explicit formula and equals minimizing $S$ subject to those restrictions.
* **Heteroscedasticity.** If the variance is not constant, OLS stays unbiased but its standard errors are wrong. Fixes: weighted least squares, heteroscedasticity-consistent standard errors, or transforming the target (e.g. $\log y$).
* **Regularization.** With many or collinear features, ridge ($+\lambda\lVert\boldsymbol\theta\rVert_2^2$) and lasso ($+\lambda\lVert\boldsymbol\theta\rVert_1$) trade a little bias for lower variance.
### 3.12 Numerical note
 
The notebook solves $(X^\top X)\boldsymbol\theta=X^\top\mathbf y$ with `np.linalg.solve` rather than forming $(X^\top X)^{-1}$ explicitly, which is faster and more stable. Forming $X^\top X$ squares the condition number of the problem, so for very ill-conditioned data QR or SVD (as in `np.linalg.lstsq`) is preferred. The notebook cross-checks against `lstsq`. The cost is $O(np^2+p^3)$.
 
### 3.13 Diagnostics worth plotting
 
* Residuals vs. fitted values: a "fan" shape means heteroscedasticity; curvature means non-linearity.
* Residuals vs. each feature, and vs. features *not* in the model (a pattern suggests adding them).
* Residuals vs. the previous residual (serial correlation, mainly for time series).
> **Caveat for this dataset:** `median_house_value` is **capped at 500,001**, which violates the assumption that the error is independent of the regressors at the top of the range and limits how well any linear model fits expensive blocks.
 
---
 
## 4. Gradient Descent
 
### 4.1 Idea
 
Gradient descent is a **first-order iterative** method for minimizing a differentiable multivariable function $J:\mathbb R^p\to\mathbb R$. At each step it moves **against the gradient**, because the negative gradient is the direction of steepest local decrease. (Moving *with* the gradient is gradient *ascent*, used to maximize.)
 
Mountain analogy: you are in thick fog and cannot see the valley. At each point you measure the local slope (differentiation is the "instrument"), walk downhill for a while (the step size), then measure again. You may end in a hollow (a local minimum or a saddle point) instead of the true bottom, but if the function is convex there is only one bottom.
 
Historically it is attributed to Cauchy (1847), with a similar method proposed independently by Hadamard (1907), and its convergence for non-linear problems studied by Haskell Curry (1944). Its stochastic variant (SGD) is the basic algorithm for training most deep neural networks.
 
### 4.2 The update rule
 
$$
\boxed{\;\boldsymbol\theta^{(t+1)}=\boldsymbol\theta^{(t)}-\alpha_t\,\nabla J\!\left(\boldsymbol\theta^{(t)}\right)\;}
$$
 
where $\alpha_t>0$ is the **step size** (learning rate). Why it works: by a first-order Taylor expansion,
 
$$
J(\boldsymbol\theta-\alpha\nabla J)\approx J(\boldsymbol\theta)-\alpha\lVert\nabla J(\boldsymbol\theta)\rVert^2 ,
$$
 
so for small enough $\alpha$ we get $J(\boldsymbol\theta^{(t+1)})\le J(\boldsymbol\theta^{(t)})$. The sequence of function values is monotonically non-increasing, and under suitable assumptions it converges to a minimum. The step size may change at each iteration.
 
### 4.3 Why the negative gradient? (dimension-independent argument)
 
For a unit direction $\mathbf u$, the instantaneous rate of change of $J$ is the directional derivative $\nabla J\cdot\mathbf u$. By the **Cauchy–Schwarz inequality**,
 
$$
|\nabla J\cdot\mathbf u|\le\lVert\nabla J\rVert\,\lVert\mathbf u\rVert ,
$$
 
with equality exactly when $\mathbf u$ is parallel to $\nabla J$. So the steepest descent direction is $-\nabla J/\lVert\nabla J\rVert$ in **any number of dimensions**, which is why the method works identically for 2 features or 11. The negative gradient is also orthogonal to the contour (level) line through the current point.
 
### 4.4 General descent directions
 
More generally one can use $\boldsymbol\theta\leftarrow\boldsymbol\theta+\alpha\,\mathbf d$ with any direction $\mathbf d$ satisfying $\mathbf d\cdot\nabla J<0$ (the angle between $\mathbf d$ and $-\nabla J$ is below $90^\circ$). Philip Wolfe argued that clever, non-steepest directions can pay off in practice, since a smaller slope sustained over a longer distance can beat a steeper but short one. Good $(\alpha,\mathbf d)$ pairs can be obtained by:
 
* **Line search** along $\mathbf d$, e.g. satisfying the **Wolfe conditions**, or the cheaper **backtracking line search**.
* Using the **Hessian** (if $J$ is twice differentiable), a **Lipschitz constant** of $\nabla J$, or a custom local model of $J$ to bound the achievable decrease.
* The **Barzilai–Borwein** step size, which uses the last two iterates:
$$
\alpha_t=\frac{\left|(\boldsymbol\theta^{(t)}-\boldsymbol\theta^{(t-1)})^\top\big(\nabla J(\boldsymbol\theta^{(t)})-\nabla J(\boldsymbol\theta^{(t-1)})\big)\right|}{\big\lVert\nabla J(\boldsymbol\theta^{(t)})-\nabla J(\boldsymbol\theta^{(t-1)})\big\rVert^2}
$$
 
**Choosing $\alpha$ is a real practical problem.** Too small and convergence is slow; too large and the iterates overshoot and diverge.
 
### 4.5 Convergence
 
* If $J$ is **convex**, every local minimum is global, so GD can reach the global solution.
* If additionally $\nabla J$ is **$L$-Lipschitz** (the function is "$L$-smooth") and $\alpha\le 1/L$, the error in the objective decreases as $J(\boldsymbol\theta^{(t)})-J^\star=O(1/t)$.
* If $J$ is also **$\mu$-strongly convex**, GD with a fixed step converges **linearly** (geometrically): the error shrinks by a constant factor each iteration.
* **Nesterov acceleration** improves the convex, smooth rate from $O(1/t)$ to $O(1/t^2)$, which is optimal for first-order methods.
### 4.6 Gradient descent for linear systems
 
Solving a linear system can be recast as minimizing a quadratic.
 
* For a symmetric positive-definite $A$ and $A\mathbf x=\mathbf b$, minimize $F(\mathbf x)=\tfrac12\mathbf x^\top A\mathbf x-\mathbf b^\top\mathbf x$; then $\nabla F=A\mathbf x-\mathbf b$ is the negative residual.
* For a general matrix, **linear least squares** minimizes $F(\mathbf x)=\lVert A\mathbf x-\mathbf b\rVert^2$, with $\nabla F=2A^\top(A\mathbf x-\mathbf b)$. This is exactly our regression problem.
For a quadratic, the **optimal step** along the residual $\mathbf r_t=\mathbf b-A\mathbf x_t$ can be computed analytically (exact line search):
 
$$
\alpha_t=\frac{\mathbf r_t^\top\mathbf r_t}{\mathbf r_t^\top A\,\mathbf r_t},\qquad \mathbf x_{t+1}=\mathbf x_t+\alpha_t\mathbf r_t,\qquad \mathbf r_{t+1}=\mathbf r_t-\alpha_tA\mathbf r_t .
$$
 
(The last recurrence avoids a second multiplication by $A$ per iteration.)
 
Two key facts:
 
* The number of iterations grows with the **condition number** $\kappa=\lambda_{\max}/\lambda_{\min}$ of $A$, while conjugate gradient depends roughly on $\sqrt\kappa$, which is why CG is usually preferred for linear systems.
* With exact line search, successive residuals are **orthogonal**: $\mathbf r_{t+1}^\top\mathbf r_t=0$. In an elongated valley this makes the path **zig-zag**, since each step must undo the overshoot of the previous one. Poor conditioning is the root cause of slow convergence.
### 4.7 Remedies and relatives
 
| Technique | Idea |
|---|---|
| **Preconditioning / feature scaling** | Reshape the geometry so level sets look like concentric circles ($\kappa\to1$) |
| **Momentum (heavy ball)** | Add a fraction of the previous update to break the zig-zag; for quadratics its rate matches conjugate gradient asymptotically |
| **Nesterov acceleration** | A look-ahead momentum variant with the optimal $O(1/t^2)$ rate for convex smooth problems |
| **Adaptive methods** (Adam, etc.) | Per-parameter step sizes using moving averages of gradients |
| **Newton / quasi-Newton (BFGS, L-BFGS)** | Use curvature information; fewer iterations but costlier ones |
| **Stochastic / mini-batch GD** | Use a random subset of the data per step; scales to huge datasets |
| **Projected GD** | Project back onto a constraint set after each step |
| **Mirror descent** | Generalization; GD is the special case using squared Euclidean distance as the Bregman divergence |
 
Gradient descent can also be viewed as **Euler's method** applied to the gradient-flow ODE $\dot{\boldsymbol\theta}=-\nabla J(\boldsymbol\theta)$.
 
---
 
## 5. Gradient descent applied to least squares
 
This section connects the two halves of the README.
 
### 5.1 The loss used in the notebook
 
The notebook minimizes the **mean** squared error (the sum divided by $n$, which keeps gradients at a scale independent of dataset size):
 
$$
J(\boldsymbol\theta)=\frac1n\lVert X\boldsymbol\theta-\mathbf y\rVert^2=\frac1n\sum_{i=1}^n\left(\mathbf x_i^\top\boldsymbol\theta-y_i\right)^2 .
$$
 
Dividing by $n$ does not change the minimizer. It is the same as OLS.
 
### 5.2 Gradient and Hessian
 
$$
\nabla J(\boldsymbol\theta)=\frac2n X^\top(X\boldsymbol\theta-\mathbf y),
\qquad
\nabla^2 J=\frac2n X^\top X=:H .
$$
 
Component-wise, for parameter $\theta_j$: $\ \dfrac{\partial J}{\partial\theta_j}=\dfrac2n\sum_i(\hat y_i-y_i)\,x_{ij}$, and for the intercept $\dfrac{\partial J}{\partial\theta_0}=\dfrac2n\sum_i(\hat y_i-y_i)$.
 
The GD update is therefore
 
$$
\boldsymbol\theta^{(t+1)}=\boldsymbol\theta^{(t)}-\frac{2\alpha}{n}X^\top\!\left(X\boldsymbol\theta^{(t)}-\mathbf y\right).
$$
 
Setting the gradient to zero reproduces the normal equations $X^\top X\boldsymbol\theta=X^\top\mathbf y$, so **GD converges to the OLS solution**.
 
### 5.3 Exact convergence analysis (quadratic case)
 
Let $\hat{\boldsymbol\theta}$ be the OLS solution and $\mathbf e_t=\boldsymbol\theta^{(t)}-\hat{\boldsymbol\theta}$. Since $\nabla J(\boldsymbol\theta)=H(\boldsymbol\theta-\hat{\boldsymbol\theta})$,
 
$$
\mathbf e_{t+1}=(I-\alpha H)\,\mathbf e_t\quad\Rightarrow\quad\mathbf e_t=(I-\alpha H)^t\mathbf e_0 .
$$
 
Let $\lambda_1,\dots,\lambda_p$ be the eigenvalues of $H$, with $\mu=\lambda_{\min}>0$ and $L=\lambda_{\max}$. In the eigenbasis, each component of the error is multiplied by $(1-\alpha\lambda_i)^t$. Therefore:
 
* **Convergence condition:** $\;|1-\alpha\lambda_i|<1\ \ \forall i\iff 0<\alpha<\dfrac{2}{L}$.
* **Best fixed step:** $\alpha^\star=\dfrac{2}{L+\mu}$, giving a contraction factor
$$
\rho=\frac{\kappa-1}{\kappa+1},\qquad \kappa=\frac{L}{\mu}.
$$
* **Iterations needed** to shrink the error by a factor $\epsilon$ grow roughly like $\kappa\ln(1/\epsilon)$.
So convergence speed is governed by the **condition number of $X^\top X$**. Large $\kappa$ (features on very different scales or highly correlated) means a long, narrow valley and slow zig-zagging.
 
### 5.4 Why the notebook standardizes the features
 
With raw features such as `total_rooms` (thousands) next to `median_income` (units), the eigenvalues of $H$ differ by many orders of magnitude, so $\kappa$ is enormous and a single learning rate cannot work well for all directions. After standardizing each feature to zero mean and unit variance,
 
$$
\frac1n X^\top X=\begin{pmatrix}1&\mathbf 0^\top\\\mathbf 0&R\end{pmatrix},
$$
 
where $R$ is the **correlation matrix** of the features. The intercept direction decouples (the columns are centered) and all features have the same scale. Then $H=2\begin{pmatrix}1&\mathbf 0\\\mathbf 0&R\end{pmatrix}$, and the learning rate $\alpha=0.1$ used in the notebook is stable as long as $2\alpha\lambda_{\max}(R)<2$, i.e. $\lambda_{\max}(R)<10$. You can verify the numbers yourself:
 
```python
H = 2 / len(ytr) * (np.asarray(Xtr_f).T @ np.asarray(Xtr_f))      # features only
eig = np.linalg.eigvalsh(H)
print("L =", eig.max(), " mu =", eig.min(), " kappa =", eig.max() / eig.min())
print("Stable if alpha < 2/L =", 2 / eig.max())
```
 
Remaining slowness comes from correlated features (e.g. rooms, bedrooms, households), which make $\lambda_{\min}(R)$ small.
 
### 5.5 Algorithm (what the notebook does)
 
```
initialize w = 0, b = 0
repeat for T iterations:
    loss, (grad_w, grad_b) = value_and_grad(J)(w, b)     # automatic differentiation
    w ← w − α · grad_w
    b ← b − α · grad_b
```
 
---
 
## 6. Automatic differentiation
 
Writing gradients by hand is error-prone for complicated models. **Automatic differentiation (AD)** computes exact derivatives of a program by applying the chain rule to the elementary operations it executes. It is neither symbolic differentiation (no giant expressions) nor numerical finite differences (no truncation or round-off error from a step size $h$).
 
For a composition $J=f_m\circ\dots\circ f_1$:
 
$$
\frac{\partial J}{\partial\boldsymbol\theta}=\frac{\partial f_m}{\partial f_{m-1}}\cdots\frac{\partial f_2}{\partial f_1}\frac{\partial f_1}{\partial\boldsymbol\theta}.
$$
 
* **Forward mode** multiplies these Jacobians from the input side. It is cheap when there are few inputs and many outputs.
* **Reverse mode** (backpropagation) multiplies from the output side. It is cheap when there are **many inputs and one scalar output**, which is exactly a loss function with $p$ parameters. One forward pass plus one backward pass gives the **whole gradient** at a cost of a small constant times evaluating $J$.
`jax.grad` / `jax.value_and_grad` use reverse mode. In the notebook:
 
```python
def loss_fn(params, X, y):
    pred = X @ params["w"] + params["b"]
    return jnp.mean((pred - y) ** 2)
 
loss_and_grad = jax.jit(jax.value_and_grad(loss_fn))
```
 
* Differentiation is taken with respect to the first argument, `params`, which is a **pytree** (a dictionary), so the gradient comes back with the same structure: `{"w": ∂J/∂w, "b": ∂J/∂b}`.
* `jax.jit` compiles the function, making the loop fast.
* `jax_enable_x64` switches to float64 so the GD result can be compared with OLS to many digits.
**Verification.** The notebook checks the autodiff gradient against the analytical formulas
 
$$
\nabla_{\mathbf w}J=\frac2n X_f^\top(\hat{\mathbf y}-\mathbf y),\qquad \frac{\partial J}{\partial b}=\frac2n\sum_i(\hat y_i-y_i),
$$
 
and the differences are at floating-point precision. The same code would work unchanged for models with no hand-derived gradient (e.g. a neural network).
 
---
 
## 7. Feature standardization and recovering original coefficients
 
Each feature is transformed with **training-set** statistics (never test statistics, to avoid leakage):
 
$$
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}.
$$
 
Suppose the model fitted on standardized features is $\hat y=\theta_0+\sum_j\theta_j z_j$. Substituting $z_j$ gives a model in the original units, $\hat y=b+\sum_j w_j x_j$, with
 
$$
w_j=\frac{\theta_j}{\sigma_j},\qquad b=\theta_0-\sum_{j}\frac{\theta_j\,\mu_j}{\sigma_j}.
$$
 
Both parametrizations give identical predictions. OLS is **invariant** to such rescaling (the fitted values do not change), whereas gradient descent is not. Its *speed* depends on the scaling (Section 5.4).
 
Standardized coefficients are also directly comparable in magnitude: $\theta_j$ is the change in the target (in \$100k) for a one-standard-deviation increase of feature $j$, holding the others fixed.
 
---
 
## 8. OLS vs. gradient descent
 
| | OLS (normal equations) | Gradient descent (autodiff) |
|---|---|---|
| Type | Direct, closed form | Iterative |
| Result | Exact optimum (up to floating point) | Approximation that converges to the optimum |
| Hyperparameters | None | Learning rate $\alpha$, number of iterations |
| Feature scaling | Not needed | Strongly recommended |
| Cost | $O(np^2+p^3)$, memory $O(p^2)$ | $O(np)$ per iteration |
| Needs $X^\top X$ invertible | Yes (no perfect collinearity) | No (still converges to *a* minimizer; with a rank-deficient $X$ the minimizer is not unique) |
| Scales to huge $n$ or $p$ | Poorly | Well (especially stochastic/mini-batch) |
| Extends to models without closed form | No | **Yes**: any differentiable loss |
| Convergence | N/A | Linear rate governed by $\kappa(X^\top X)$ |
 
Because the least-squares loss is convex, **both methods end at the same parameters**. The notebook confirms this with a side-by-side table and a loss curve that approaches the OLS minimum.

# Linear Regression: Ordinary Least Squares and Gradient Descent

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/cristopherbaca/GradientDescent/blob/main/main.ipynb)

This project predicts California house prices with multiple linear regression, implemented from scratch and solved in two ways: Ordinary Least Squares (the normal equations) and gradient descent, with gradients from JAX automatic differentiation. [`main.ipynb`](main.ipynb) contains the code and results; the rest of this page explains the mathematics.

## Results

The model uses 11 features and is trained on 17,000 observations and tested on 3,000. The target is in units of \$100,000.

| Method | Train MSE | Train R² | Test MSE | Test R² |
|---|---|---|---|---|
| OLS | 0.4690 | 0.6513 | 0.4746 | 0.6290 |
| Gradient descent (α = 0.1, 3,000 iterations) | 0.4690 | 0.6513 | 0.4746 | 0.6290 |

Both methods reach the same solution: the two parameter vectors differ by only 2.9 × 10⁻⁴ (Euclidean distance).

Momentum makes a large difference to speed. After 1,000 iterations, plain gradient descent with the best fixed step is still 7.8 × 10⁻⁴ away from the OLS solution, while heavy-ball momentum reaches floating-point precision in about 350. The plots are in the notebook.

## Running the notebook

Use the Colab button above, or run it locally:

```bash
git clone https://github.com/cristopherbaca/GradientDescent.git
cd GradientDescent
pip install numpy pandas scipy matplotlib jax notebook
jupyter notebook main.ipynb
```

The notebook uses the California housing files that ship with Google Colab, and downloads the same files when run elsewhere. If the download fails on macOS with a `CERTIFICATE_VERIFY_FAILED` error, run `Install Certificates.command` from your Python folder in Applications.

## Contents

1. [The model](#1-the-model)
2. [Ordinary Least Squares](#2-ordinary-least-squares)
3. [Gradient descent](#3-gradient-descent)
4. [Gradient descent applied to least squares](#4-gradient-descent-applied-to-least-squares)
5. [Automatic differentiation](#5-automatic-differentiation)
6. [Feature standardization](#6-feature-standardization)
7. [OLS vs. gradient descent](#7-ols-vs-gradient-descent)

---

## 1. The model

```math
y_i = \theta_0 + \theta_1 x_{i1} + \dots + \theta_k x_{ik} + \varepsilon_i = \mathbf{x}_i^\top\boldsymbol\theta + \varepsilon_i
\qquad\Longleftrightarrow\qquad
\mathbf{y} = X\boldsymbol\theta + \boldsymbol\varepsilon
```

| Symbol | Meaning |
|---|---|
| $n$ | number of observations |
| $k$ | number of features |
| $p=k+1$ | number of parameters |
| $X$ | $n\times p$ design matrix |
| $\mathbf y$ | vector of $n$ targets |
| $\boldsymbol\theta$ | vector of $p$ parameters |
| $\boldsymbol\varepsilon$ | vector of $n$ errors |

The first column of $X$ is all ones, so $`\theta_0`$ is the **intercept**. Without it the fitted hyperplane would be forced through the origin.

The model must be linear in the **parameters**, not in the raw features. You can add $x^2$, $\log x$, products or ratios (such as rooms per household) and it is still a linear model.

---

## 2. Ordinary Least Squares

### 2.1 Goal

OLS picks the parameters that minimize the **sum of squared residuals**. For a candidate $\mathbf b$, the residual $`y_i-\mathbf x_i^\top\mathbf b`$ is the vertical distance between a point and the fitted hyperplane:

```math
S(\mathbf{b})=\sum_{i=1}^{n}\left(y_i-\mathbf{x}_i^\top\mathbf{b}\right)^2=\lVert \mathbf{y}-X\mathbf{b}\rVert_2^2,
\qquad
\hat{\boldsymbol\theta}=\arg\min_{\mathbf{b}} S(\mathbf{b}).
```

The system $X\boldsymbol\theta=\mathbf y$ is **overdetermined** ($n\gg p$) and generally has no exact solution. OLS finds the best approximate one in the Euclidean norm.

### 2.2 The normal equations

Expand $S$:

```math
S(\mathbf{b})=\mathbf{y}^\top\mathbf{y}-2 \mathbf{b}^\top X^\top\mathbf{y}+\mathbf{b}^\top X^\top X \mathbf{b}.
```

Using $`\nabla_{\mathbf b}(\mathbf{a}^\top\mathbf{b})=\mathbf{a}`$ and, for symmetric $A$, $`\nabla_{\mathbf b}(\mathbf{b}^\top A\mathbf{b})=2A\mathbf{b}`$:

```math
\nabla S(\mathbf{b})=-2X^\top\mathbf{y}+2X^\top X \mathbf{b}.
```

Setting the gradient to zero gives the **normal equations**. If $X^\top X$ is invertible, they have a unique solution:

```math
\boxed{ X^\top X \hat{\boldsymbol\theta}=X^\top\mathbf{y} }
\qquad\Longrightarrow\qquad
\boxed{ \hat{\boldsymbol\theta}=(X^\top X)^{-1}X^\top\mathbf{y} }
```

* $X^\top X$ is the $p\times p$ **Gram matrix**.
* $(X^\top X)^{-1}X^\top$ is the **Moore–Penrose pseudoinverse** $X^{+}$ when $X$ has full column rank.

### 2.3 Why this is the global minimum

The Hessian is $\nabla^2 S=2X^\top X$. If the columns of $X$ are linearly independent, then $\mathbf v^\top X^\top X\mathbf v=\lVert X\mathbf v\rVert^2>0$ for every $\mathbf v\neq 0$. The Hessian is **positive definite**, so $S$ is strictly convex and the stationary point is the **unique global minimum**.

### 2.4 Geometric view: a projection

The fitted values are

```math
\hat{\mathbf y}=X\hat{\boldsymbol\theta}=P\mathbf y,
\qquad P=X(X^\top X)^{-1}X^\top .
```

* $P$ is the **hat (projection) matrix**: it "puts a hat on $\mathbf y$".
* $`M=I_n-P`$ is the **residual-maker matrix**, and the residuals are $\hat{\boldsymbol\varepsilon}=M\mathbf y$.
* Both are symmetric and idempotent, with $PX=X$ and $MX=0$.

The normal equations can be rewritten as $X^\top\hat{\boldsymbol\varepsilon}=\mathbf 0$: **the residual vector is orthogonal to every column of $X$**. So $\hat{\mathbf y}$ is the orthogonal projection of $\mathbf y$ onto the column space of $X$. Because one column is all ones, the residuals sum to zero.

### 2.5 Estimating the noise variance

The error variance $\sigma^2$ is estimated with a degrees-of-freedom correction:

```math
s^2=\frac{\hat{\boldsymbol\varepsilon}^\top\hat{\boldsymbol\varepsilon}}{n-p}.
```

$s^2$ is unbiased. The maximum-likelihood estimate divides by $n$ instead, so it is biased downward. $s=\sqrt{s^2}$ is the **standard error of the regression**.

### 2.6 Goodness of fit

With $`\mathrm{TSS}=\sum_i(y_i-\bar y)^2`$ and $\mathrm{RSS}=S(\hat{\boldsymbol\theta})$:

```math
R^2=1-\frac{\mathrm{RSS}}{\mathrm{TSS}},
\qquad
R^2_{\text{adj}}=1-\left(1-R^2\right)\frac{n-1}{n-p}.
```

* On the training data, with an intercept, $R^2$ lies in $[0,1]$ and is the share of variation explained.
* On test data $R^2$ **can be negative**, meaning the model does worse than predicting the test mean.
* Training $R^2$ never decreases when you add a feature, even a useless one. Adjusted $R^2$ penalizes this.

The notebook reports $\mathrm{MSE}=\mathrm{RSS}/n$ and $R^2$ on both the train and test sets.

### 2.7 Assumptions and what they buy you

| Assumption | Statement | Needed for |
|---|---|---|
| **Linearity** | $\mathbf y=X\boldsymbol\theta+\boldsymbol\varepsilon$ is the correct model | unbiasedness |
| **Exogeneity** | $`\mathbb E[\varepsilon_i\mid X]=0`$ | unbiasedness, consistency |
| **Homoscedasticity** | $`\mathrm{Var}(\varepsilon_i\mid X)=\sigma^2`$ | efficiency, valid standard errors |
| **No autocorrelation** | $`\mathrm{Cov}(\varepsilon_i,\varepsilon_j\mid X)=0`$ for $i\ne j$ | efficiency, valid standard errors |
| **No perfect multicollinearity** | $\mathrm{rank}(X)=p$ | a unique solution |
| **Normal errors** (optional) | $`\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\sigma^2 I_n)`$ | exact finite-sample tests, MLE equivalence |

**Multicollinearity.** If one column is an exact linear combination of others (a duplicated column, or the same temperature in °C and °F), $X^\top X$ is singular and the coefficients are not identifiable. Near-collinearity does not break consistency but inflates standard errors. Here `total_rooms`, `total_bedrooms`, `population` and `households` are strongly correlated, so interpret their individual coefficients with care.

### 2.8 Statistical properties

**Unbiasedness.** Substituting $\mathbf y=X\boldsymbol\theta+\boldsymbol\varepsilon$:

```math
\hat{\boldsymbol\theta}=\boldsymbol\theta+(X^\top X)^{-1}X^\top\boldsymbol\varepsilon
\quad\Rightarrow\quad
\mathbb E[\hat{\boldsymbol\theta}\mid X]=\boldsymbol\theta .
```

**Covariance.** With homoscedastic, uncorrelated errors:

```math
\mathrm{Var}(\hat{\boldsymbol\theta}\mid X)=\sigma^2(X^\top X)^{-1},
\qquad
\widehat{\mathrm{se}}(\hat\theta_j)=\sqrt{s^2 [(X^\top X)^{-1}]_{jj}} .
```

**Gauss–Markov theorem.** Under these conditions (normality not needed), OLS is the **Best Linear Unbiased Estimator (BLUE)**: for any other linear unbiased $\tilde{\boldsymbol\theta}$, the matrix $\mathrm{Var}(\tilde{\boldsymbol\theta})-\mathrm{Var}(\hat{\boldsymbol\theta})$ is positive semidefinite.

**Normal errors.** If $\boldsymbol\varepsilon\sim\mathcal N(\mathbf 0,\sigma^2I)$, then, conditional on $X$,

```math
\hat{\boldsymbol\theta}\sim\mathcal N\left(\boldsymbol\theta,\ \sigma^2(X^\top X)^{-1}\right),
\qquad
\frac{(n-p) s^2}{\sigma^2}\sim\chi^2_{n-p},
```

and $\hat{\boldsymbol\theta}$ is independent of $s^2$, which underlies the t- and F-tests. OLS then reaches the Cramér–Rao bound, so it is optimal among *all* unbiased estimators.

**Maximum likelihood.** With normal errors the log-likelihood is

```math
\ell(\boldsymbol\theta,\sigma^2)=-\frac n2\ln(2\pi\sigma^2)-\frac{1}{2\sigma^2}\lVert\mathbf y-X\boldsymbol\theta\rVert^2 .
```

Maximizing over $\boldsymbol\theta$ means minimizing $\lVert\mathbf y-X\boldsymbol\theta\rVert^2$, so **the MLE of $\boldsymbol\theta$ equals the OLS estimator**.

**Method of moments.** OLS also solves the sample version of $`\mathbb E[\mathbf x_i(y_i-\mathbf x_i^\top\boldsymbol\theta)]=\mathbf 0`$: $p$ conditions for $p$ parameters.

**Large samples.** For i.i.d. data with finite moments, OLS is consistent and asymptotically normal without normal errors. In the homoscedastic case:

```math
\sqrt{n} (\hat{\boldsymbol\theta}-\boldsymbol\theta)\ \xrightarrow{d}\ \mathcal N\left(\mathbf 0,\ \sigma^2 Q_{xx}^{-1}\right),\qquad Q_{xx}=\mathrm{plim}\tfrac1n X^\top X .
```

An approximate $(1-\alpha)$ confidence interval is $`\hat\theta_j\pm q_{1-\alpha/2}\widehat{\mathrm{se}}(\hat\theta_j)`$, where $q$ is a standard normal quantile.

### 2.9 Hypothesis tests

**t-test** for one coefficient, $`H_0:\theta_j=0`$:

```math
t_j=\frac{\hat\theta_j}{\widehat{\mathrm{se}}(\hat\theta_j)}
```

Under normal errors it follows a Student-$t$ distribution with $n-p$ degrees of freedom; otherwise it is asymptotically normal.

**F-test** for overall significance, $`H_0:\theta_1=\dots=\theta_k=0`$:

```math
F=\frac{(\mathrm{TSS}-\mathrm{RSS})/(p-1)}{\mathrm{RSS}/(n-p)}\ \sim\ F_{p-1,\ n-p}\quad\text{under }H_0\text{ and normality}
```

Other tools:

* The **Chow test** checks whether two subsamples share the same coefficients.
* **AIC** and **BIC** compare alternative models; smaller is better.

### 2.10 Leverage and influence

The diagonal entries of $P$, $`h_i=\mathbf x_i^\top(X^\top X)^{-1}\mathbf x_i`$, are the **leverages**:

```math
0\le h_i\le 1,\qquad \sum_i h_i=p,
```

so their average is $p/n$. Dropping observation $i$ changes the coefficients by

```math
\hat{\boldsymbol\theta}-\hat{\boldsymbol\theta}_{(i)}=\frac{(X^\top X)^{-1}\mathbf x_i \hat\varepsilon_i}{1-h_i}\qquad(h_i<1).
```

Points with both high leverage and a large residual have a strong pull on the fit and deserve inspection.

### 2.11 Further results

**Frisch–Waugh–Lovell theorem.** Split $`X=[X_1\ X_2]`$ and let $`M_1=I-X_1(X_1^\top X_1)^{-1}X_1^\top`$. Regressing $`M_1\mathbf y`$ on $`M_1X_2`$ gives the same estimate of $`\boldsymbol\theta_2`$, and the same residuals, as the full regression. For example, a regression with an intercept matches a regression on de-meaned variables without one.

**Constrained least squares.** Under the linear restrictions $Q^\top\boldsymbol\theta=\mathbf c$ (with $Q$ of full column rank), the minimizer is

```math
\hat{\boldsymbol\theta}_R=\hat{\boldsymbol\theta}-(X^\top X)^{-1}Q\left[Q^\top(X^\top X)^{-1}Q\right]^{-1}\left(Q^\top\hat{\boldsymbol\theta}-\mathbf c\right).
```

**Heteroscedasticity.** OLS stays unbiased, but the usual standard errors are wrong. Remedies include weighted least squares, heteroscedasticity-consistent standard errors and transforming the target (e.g. $\log y$).

**Regularization.** With many or collinear features, ridge (penalty $`\lambda\lVert\boldsymbol\theta\rVert_2^2`$) and lasso (penalty $`\lambda\lVert\boldsymbol\theta\rVert_1`$) trade a little bias for lower variance. The intercept is usually not penalized.

### 2.12 Numerical note

The notebook solves $X^\top X\boldsymbol\theta=X^\top\mathbf y$ with `np.linalg.solve` instead of inverting $X^\top X$, which is faster and more stable. Forming $X^\top X$ still squares the condition number, so for ill-conditioned data prefer QR or SVD (as in `np.linalg.lstsq`). The notebook cross-checks against `lstsq`. The cost is $O(np^2+p^3)$.

### 2.13 Diagnostics worth plotting

* **Residuals vs. fitted values.** A fan shape suggests heteroscedasticity and curvature suggests non-linearity.
* **Residuals vs. features**, including ones *not* in the model. A pattern suggests adding a term.
* **Residuals vs. previous residual.** This reveals serial correlation, mainly in time series.

> **Caveat for this dataset:** `median_house_value` is **capped at $500,001**. This censoring biases a linear fit and limits how well it predicts expensive blocks.

---

## 3. Gradient descent

### 3.1 Idea

Gradient descent is a **first-order iterative** method for minimizing a differentiable function $J:\mathbb R^p\to\mathbb R$. At each step it moves **against the gradient**, the direction of steepest local decrease.

Picture walking down a mountain in thick fog. You cannot see the valley, so you measure the local slope, walk downhill a little and measure again. You may stop in a hollow or on a flat saddle, but if the function is convex, any minimum you reach is the true bottom.

The method is attributed to Cauchy (1847). Its stochastic variant (SGD) is the basis for training deep neural networks.

### 3.2 The update rule

```math
\boxed{\ \boldsymbol\theta^{(t+1)}=\boldsymbol\theta^{(t)}-\alpha_t \nabla J\left(\boldsymbol\theta^{(t)}\right)\ }
```

Here $`\alpha_t>0`$ is the **step size** (learning rate). By a first-order Taylor expansion,

```math
J(\boldsymbol\theta-\alpha\nabla J)\approx J(\boldsymbol\theta)-\alpha\lVert\nabla J(\boldsymbol\theta)\rVert^2 ,
```

so a small enough step does not increase $J$. A step that is too small makes convergence slow; one that is too large overshoots and can diverge.

### 3.3 Why the negative gradient?

The rate of change of $J$ along a unit direction $\mathbf u$ is $\nabla J\cdot\mathbf u$. By the **Cauchy–Schwarz inequality**,

```math
|\nabla J\cdot\mathbf u|\le\lVert\nabla J\rVert ,
```

with equality exactly when $\mathbf u$ is parallel to $\nabla J$. So the steepest descent direction is $-\nabla J/\lVert\nabla J\rVert$ in **any number of dimensions**. It is also orthogonal to the contour line through the current point.

### 3.4 Other descent directions and step sizes

Any direction $\mathbf d$ with $\mathbf d\cdot\nabla J<0$ is a descent direction. Step sizes can be chosen in several ways:

* A **line search** along $\mathbf d$, for example one satisfying the **Wolfe conditions**, or the cheaper **backtracking** search.
* Curvature information, such as the **Hessian** or a **Lipschitz constant** of $\nabla J$.
* The **Barzilai–Borwein** step, built from the last two iterates.

With $\Delta\boldsymbol\theta=\boldsymbol\theta^{(t)}-\boldsymbol\theta^{(t-1)}$ and $\Delta\mathbf g=\nabla J(\boldsymbol\theta^{(t)})-\nabla J(\boldsymbol\theta^{(t-1)})$, the Barzilai–Borwein step is

```math
\alpha_t=\frac{|\Delta\boldsymbol\theta^\top\Delta\mathbf g|}{\lVert\Delta\mathbf g\rVert^2}.
```

### 3.5 Convergence

Assume a minimum value $J^\star$ is attained.

* If $J$ is **convex**, every local minimum is global.
* If $J$ is also **$L$-smooth** ($\nabla J$ is $L$-Lipschitz) and $\alpha\le 1/L$, then $J(\boldsymbol\theta^{(t)})-J^\star=O(1/t)$.
* If $J$ is also **$\mu$-strongly convex**, convergence is **linear** (geometric): the error shrinks by a constant factor each iteration.
* **Nesterov acceleration** improves the convex smooth rate to $O(1/t^2)$, which is optimal for first-order methods.

### 3.6 Gradient descent for linear systems

Solving a linear system can be recast as minimizing a quadratic.

* For symmetric positive definite $A$, solving $A\mathbf x=\mathbf b$ is the same as minimizing $F(\mathbf x)=\tfrac12\mathbf x^\top A\mathbf x-\mathbf b^\top\mathbf x$. Here $\nabla F=A\mathbf x-\mathbf b$ is the negative residual.
* For a general matrix, **linear least squares** minimizes $F(\mathbf x)=\lVert A\mathbf x-\mathbf b\rVert^2$, with $\nabla F=2A^\top(A\mathbf x-\mathbf b)$. This is the regression problem.

In the positive definite case, the **optimal step** along the residual $`\mathbf r_t=\mathbf b-A\mathbf x_t`$ has a closed form:

```math
\alpha_t=\frac{\mathbf r_t^\top\mathbf r_t}{\mathbf r_t^\top A \mathbf r_t},\qquad \mathbf x_{t+1}=\mathbf x_t+\alpha_t\mathbf r_t,\qquad \mathbf r_{t+1}=\mathbf r_t-\alpha_tA\mathbf r_t .
```

The last recurrence avoids a second multiplication by $A$.

* The number of iterations grows with the **condition number** $`\kappa=\lambda_{\max}/\lambda_{\min}`$. Conjugate gradient depends roughly on $\sqrt\kappa$, so it is usually preferred for linear systems.
* With exact line search, successive residuals are **orthogonal**. In an elongated valley the path therefore **zig-zags**.

### 3.7 Remedies and relatives

| Technique | Idea |
|---|---|
| **Feature scaling / preconditioning** | Make level sets rounder ($\kappa$ closer to 1) |
| **Momentum (heavy ball)** | Add a fraction of the previous update to damp zig-zags |
| **Nesterov acceleration** | Momentum with a look-ahead step |
| **Adaptive methods** (Adam, etc.) | Per-parameter step sizes from moving averages of gradients |
| **Newton / quasi-Newton** (BFGS, L-BFGS) | Use curvature: fewer but costlier iterations |
| **Stochastic / mini-batch GD** | Use a random subset of the data at each step |
| **Projected GD** | Project back onto the constraint set after each step |
| **Mirror descent** | Generalizes GD to other Bregman divergences |

Gradient descent can also be viewed as **Euler's method** applied to the gradient flow $\dot{\boldsymbol\theta}=-\nabla J(\boldsymbol\theta)$.

---

## 4. Gradient descent applied to least squares

### 4.1 The loss

The notebook minimizes the **mean** squared error, which keeps the gradient's scale independent of the dataset size:

```math
J(\boldsymbol\theta)=\frac1n\lVert X\boldsymbol\theta-\mathbf y\rVert^2 .
```

Dividing by $n$ does not change the minimizer, so it is the same as OLS.

### 4.2 Gradient and Hessian

```math
\nabla J(\boldsymbol\theta)=\frac2n X^\top(X\boldsymbol\theta-\mathbf y),
\qquad
H=\nabla^2 J=\frac2n X^\top X .
```

The update is therefore

```math
\boldsymbol\theta^{(t+1)}=\boldsymbol\theta^{(t)}-\frac{2\alpha}{n}X^\top\left(X\boldsymbol\theta^{(t)}-\mathbf y\right).
```

Setting the gradient to zero reproduces the normal equations, so when GD converges, it reaches an **OLS solution**.

### 4.3 Exact convergence analysis

Let $`\mathbf e_t=\boldsymbol\theta^{(t)}-\hat{\boldsymbol\theta}`$. Since $\nabla J(\boldsymbol\theta)=H(\boldsymbol\theta-\hat{\boldsymbol\theta})$,

```math
\mathbf e_{t+1}=(I-\alpha H) \mathbf e_t\quad\Rightarrow\quad\mathbf e_t=(I-\alpha H)^t\mathbf e_0 .
```

Let $\mu>0$ and $L$ be the smallest and largest eigenvalues of $H$. Along each eigenvector with eigenvalue $`\lambda_i`$, the error is multiplied by $`(1-\alpha\lambda_i)^t`$. Therefore:

* GD converges from every start **if and only if** $0<\alpha<2/L$.
* The best fixed step is $\alpha^\star=2/(L+\mu)$, with contraction factor $\rho$ given below.
* The iterations needed to shrink the error to a fraction $\epsilon$ grow roughly like $\kappa\ln(1/\epsilon)$.

```math
\rho=\frac{\kappa-1}{\kappa+1},\qquad \kappa=\frac{L}{\mu}
```

So speed is governed by the **condition number of $X^\top X$**. A large $\kappa$, from very different feature scales or strong correlation, means a long narrow valley and slow progress.

### 4.4 Why the features are standardized

With raw features such as `total_rooms` (thousands) next to `median_income` (units), $\kappa$ is enormous and no single learning rate works well in every direction. After standardizing each feature,

```math
\frac1n X^\top X=\begin{pmatrix}1&\mathbf 0^\top\\\mathbf 0&R\end{pmatrix},
\qquad
H=2\begin{pmatrix}1&\mathbf 0^\top\\\mathbf 0&R\end{pmatrix},
```

where $R$ is the **correlation matrix** of the features. The intercept decouples and all features share the same scale. The notebook's learning rate $\alpha=0.1$ is stable as long as $`\lambda_{\max}(R)<10`$. You can check this:

```python
H = 2 / len(ytr) * (np.asarray(Xtr_f).T @ np.asarray(Xtr_f))   # standardized features only
eig = np.linalg.eigvalsh(H)
print("L =", eig.max(), " mu =", eig.min(), " kappa =", eig.max() / eig.min())
print("Stable if alpha < 2/L =", 2 / eig.max())
```

The remaining slowness comes from correlated features (rooms, bedrooms, households), which make $`\lambda_{\min}(R)`$ small.

### 4.5 The training loop

The code splits $\boldsymbol\theta$ into an intercept $b$ and feature weights $\mathbf w$:

```
initialize w = 0, b = 0
repeat for T iterations:
    loss, grads = loss_and_grad({w, b}, X, y)    # automatic differentiation
    w ← w − α · grads.w
    b ← b − α · grads.b
```

---

## 5. Automatic differentiation

Writing gradients by hand is error-prone for complicated models. **Automatic differentiation (AD)** applies the chain rule to the elementary operations a program executes. It gives derivatives that are exact up to floating-point rounding, without building large symbolic expressions and without the truncation error of finite differences.

For a composition $`J=f_m\circ\dots\circ f_1`$, the derivative is a product of Jacobians:

```math
J'=f_m'\cdot f_{m-1}'\cdots f_1'
```

(each evaluated at the appropriate intermediate value).

* **Forward mode** multiplies from the input side. It is cheap with few inputs and many outputs.
* **Reverse mode** (backpropagation) multiplies from the output side. It is cheap with **many inputs and one scalar output**, such as a loss function. The whole gradient costs a small constant times one evaluation of $J$.

`jax.grad` and `jax.value_and_grad` use reverse mode:

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)      # float64, to compare closely with OLS

def loss_fn(params, X, y):
    pred = X @ params["w"] + params["b"]
    return jnp.mean((pred - y) ** 2)

loss_and_grad = jax.jit(jax.value_and_grad(loss_fn))
```

* Differentiation is with respect to the first argument, `params`. It is a **pytree** (here a dictionary), so the gradient has the same keys, `w` and `b`.
* `jax.jit` compiles the function, which makes the loop fast.

**Verification.** With $`X_f`$ the feature matrix without the column of ones, the notebook checks AD against the analytical gradient:

```math
\nabla_{\mathbf w}J=\frac2n X_f^\top(\hat{\mathbf y}-\mathbf y),\qquad \frac{\partial J}{\partial b}=\frac2n\sum_i(\hat y_i-y_i).
```

They agree to floating-point precision.

---

## 6. Feature standardization

Each feature is transformed with **training-set** statistics, never test statistics, to avoid leakage:

```math
z_{ij}=\frac{x_{ij}-\mu_j}{\sigma_j}.
```

A model $`\hat y=\theta_0+\sum_j\theta_j z_j`$ fitted on standardized features can be rewritten in the original units as $`\hat y=b+\sum_j w_j x_j`$, with

```math
w_j=\frac{\theta_j}{\sigma_j},\qquad b=\theta_0-\sum_{j}\frac{\theta_j \mu_j}{\sigma_j}.
```

Both forms give identical predictions. OLS fitted values do not change under this rescaling, but gradient descent's **speed** does (Section 4.4).

Standardized coefficients are on a common scale: $`\theta_j`$ is the change in the target (in units of \$100k) for a one-standard-deviation increase in feature $j$, holding the others fixed.

---

## 7. OLS vs. gradient descent

| | OLS (normal equations) | Gradient descent |
|---|---|---|
| Type | Direct, closed form | Iterative |
| Result | Exact optimum, up to floating point | Converges toward the optimum |
| Hyperparameters | None | Learning rate, number of iterations |
| Feature scaling | Not usually needed | Strongly recommended |
| Cost | $O(np^2+p^3)$ | $O(np)$ per iteration |
| Requires invertible $X^\top X$ | Yes | No, but the minimizer may not be unique |
| Large $p$ | Expensive | Scales better |
| Models without a closed form | No | Yes, with any differentiable loss |

When $X$ has full column rank, the least-squares loss has a single minimum, so **both methods arrive at the same parameters**, given a suitable learning rate and enough iterations. The notebook shows this with a side-by-side table and a loss curve that approaches the OLS minimum.

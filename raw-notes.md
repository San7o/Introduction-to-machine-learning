# Raw notes

Notes that need to be included in the rest of the book.

## Probability distributions

## The Data

Some exercises on real datasets.

### Bayesian filter for spam

In this first exercise, we use the Bayes theorem for spam detection. We can use
the dataset from the UC Irvine dataset
(\path{https://archive.ics.uci.edu/dataset/228/}). The dataset is composed of
5575 messages, tagged according being legitimate ham (4,827, 86.6%) or spam
(747, 13.4%).

Consider the following probability:

| Diagnostic test | Spam filter | Estimated from data as ... |
| --------------- | ----------- | ---------------------------|
| disease $D$     | message in spam $S$ |                    |
| prior $Pr(D)$   | $Pr(S)$            | fraction of spam    |
| sensitivity $Pr(+ | D)$ | $Pr("free" | S)$ | fraction of spam containing "free" |
| false positive rate $Pr(+ | \lnot D)$ | $Pr("free" | \lnot S)$ | fraction of ham
containing "free" |

The steps perform spam detection are, in order:

1. Estimate the three probabilities (in the table) on 70% of the messages
   (training set)

2. Compute $Pr(S | "free")$ with Bayes' theorem, and check it on the other 30%

3. Second test: update with the word "txt", using the posterior as the new prior
   (this assumes the two words independent given the class)

4. Change the prior: what if only 1% of the messages were spam?

Note that if an event is rare, it is much more difficult to be recognized since
its prior probability will be rare too.

### Bernoulli and Beta: Bank marketing

Given a dataset of marketing campaigns (phone calls) of a Portuguese bank
institution, (\path{https://archive.ics.uci.edu/dataset/222/}), the
classification goal is to predict if the client will subscribe. Notice that the
output is a Bernulli distribution (either subscribed or not subscribed).

Let $x_n = 1$ if call $n$ end with a subscription: $x_n \sim Bern(x | \mu )$,
$\mu$ is the _conversion rate_.

1. Maximum likelihood: $\mu_{ML} = m / N$; check that it is the maximum of:

$$\ln p(D | \mu ) = m \ln \mu + (N - m) \ln (1 - \mu )$$

2. Binimial: an operator makes 20 calls a day; how many subscriptions? $m \sim
   Bin(m | 20, \mu_{ML})$

3. Beta prior: $Beta(\mu | a, b)$ with $a = 1, b = 9$ ("about one in ten");
   posterior

$$p(\mu | D) = Beta(\mu | a + m, b + M - m)$$

4. Sequential: update after the first 10, 100, 1000, ... calls

5. Grouped: one posterior per month, with a $95%$ credible interval: small
   months get wide intervals and are pulled towards the prior

### Multinomial and Dirichlet: Online Shoppers

In an e-commerce, we have a number of interactions with the website with some
information such as operating system and browser used
(\path{https://archive.ics.uci.edu/dataset/468/}).

The OS of a session is a 1-of-K variable $x \sim Mult(x | \mu),\ K = 8$.

1. Full data: $\mu_{k, ML} = m_k / N$ with $N = 12330$: our "ground truth"

2. Pilot: we only see $N = 200$ random sessions. Some systems are never seen :
   $\mu_{k, ML} = 0$

3. Dirichlet prior $Dir(\mu | \alpha)$ with $\alpha = (1, ..., 1)$ (uniform over
   the simplex); posterior:

$$p(\mu | D) = Dir(\mu | \alpha + m), \qquad \mathbb{E}[\mu_k | D] =
\frac{\alpha_k + m_k}{\alpha_0 + N}$$

4. Credible intervals: TODO

5. Multinomial: TODO

### The Gaussian Distribution

Partial census of the Kung San people by Nancy Howell
(\path{https://github.com/rmcelreath/rethinking/blob/master/data/Howell1.csv}).
We want to study the distribution of human heights. For this dataset, we could
use either Gaussian or T-strudents distributions.

Model the height of an adult woman as $x \sim N(x | \mu, \sigma^2)$

1. Fit by maximum likelihood: $\mu_{ML} = \bar{x}$

TODO

### The multivariate gaussian

We want to study the distribution of pairs $x = (height, weight)^T$.

Model $x \sim N (x | \mu, \Sigma )$ with $D=2$

1. Fit: $\mu_{ML} = \frac{1}{N} \sum_n x_n$ and $\Sigma_{ML} = \frac{1}{N}\sum_n
   (x_n \mu_{ML}) (x_n - \mu_{ML})^T$

2. Predict: the conditional of a Gaussian is Gaussian:

$$p(w | h) = N (w | \mu_w + \frac{\Sigma_{wh}}{\Sigma_{hh}}(h - \mu_h ),
\Sigma_{ww} - \frac{\Sigma^2_{wh}}{\Sigma_{hh}})$$

3. Detect anomalies: the squared Mehalanobis distance $\Delta^2 = (x - \mu)^T
   \Sigma^{-1} (x - \mu)$ follows a $X^2$ distrivution with $D$ degrees of
   freedom; flag the points above its 99% quantile.

### Learning the parameters of a Gaussian

Focusing on the 187 heights of the Kung women dataset, read as a stream, one
woman at a time (in random order).

1. Bias of ML: thear the 187 women as a population and draw many samples of size
   $n$: on average $\sigma^2_{ML} = \frac{n-1}{n} \sigma^2$, where the
   $\frac{1}{n-1}$ estimator is unbiased

2. Sequential ML: $\mu^{(N)} = \mu^{(N - 1)} + \frac{1}{N} (x_N - \mu^{(N - 1)})$ gives exactly $\bar{x}$

3. Robbins-Monro: TODO

4. Bayesian known-precision: TODO

5. Bayesian unknown precision: TODO

### Student's T-distribution

We have a dataset containing the daily closing prices of major European stock
indices (\path{https://rdrr.io/r/datasets/EuStockMarkets.html}). We can use both
a Gaussian and a Student's T-distribution. We would notice that the Gaussian
distribution underestimates extreme losses by orders of magnitudes.

TODO

### The Keeling Curve

We have a NOAA global monitoring laboratory monitoring annual mean $CO_2$ (http://gml.noaa.gov/ccgg/trends). It has 67 rows, one per year.

1. Train on 1959-2000 only; forecast 2001-2025 and compare with what happened

2. Model: polynomial of order $M$ in $x = (year - 1990)/30$ (scaling keeps
   $\phi^T \phi$ well conditioned); $M=2$ to begin with.

3. Hyper-parameters: prior precision $\alpha = 10^{-3}$ (weak); noise precision
   $\beta = 1 / \hat{sigma}^2$ from the residuals of the least-squares fir

4. Posterior and predictive distribution:

$$S_N^{-1} = \alpha I + \beta \phi^T \phi, \qquad m_N = \beta S_N \phi^T t,
\qquad s^2(x) = \frac{1}{\beta} + \phi (x)^T S_N \phi(x)$$

5. Evaluate: fraction of the 25 feature years inside the 95% band $m(x) +- 1.96
   s(s)$; repeat for $M = 1, 3$

### Von Mises distribution: Wind at Ancona Airport

Meteostat blut hourly data, station 16191 (Ancona Flaconara, Marche), from
national weather services (http://bulk.meteostat.net/v2/hourly/16191.csv.gz). A
direction is an angle.

Model the direction at $14:00$ as $\theta \sim p(\theta | \theta_0, m) =
\frac{1}{2\pi I_0 (m)} exp(m \cos (\theta - \theta_0))$

1. The wrong way: the arithmetic mean of the degrees

2. ML mean direction: average the unit vectors $(\cos \theta_i, \sin \theta_i)$

$$\theta_0^{ML} = atan2 (\sum_i \sin \theta_i, \sum_i \cos \theta_i), \qquad
\bar{r} = ||\frac{1}{N} \sum_i (\cos \theta_i, \sin \theta_i)||$$

3. ML concentration: solve $A(m_{ML}) = \bar{r}$ with $A(m) = I_1(m) / I_0(m)$
   (bisection / brentq); check with _scipy.stats.vonmises.fit_.

4. Use the model: probability that the wind blows from the north-east quadrant
   $(0'-90')$, compared with the data

5. Compare with 03:00 (nights): does the direction change?

### The Old faithful Geyser

Dataset of 272 eruptions of Old Faithful: how long the time of the eruption, and
how long it waited before the next. Used throughout Bishop PRML.

1. 1D: waiting time $x$, micture $p(x) = \sum_{k=1}^K \pi_k N(x | \mu_k,
   \sigma_k^2)$ with $K=2$, fittend with the $M algorithm

   - E-step: responsibilities $\gamma_{nk} = \pi_k N(x_n | \mu_k, \sigma_k^2) /
     \sum_j \pi_j N(TODO)$

TODO

---

# Linear models of regression

We are now studying the problem _regression_: given an input $x$, find a real
value:

  $$f: \mathbb{R}^d \rightarrow \mathbb{R}$$

## Linear basis

We consider models obtained as a _linear combination_ of _non-linear functions_
of the input in the form:

$$y(x, W) = w_0 + \sum_{j=0}^{M-1} w_j \phi_j (x)$$

where the $\phi_i$ are known as _basis functions_. $M$ is the total number of
parameters. Using non-linear function allows to us to model a shape that is not
limited to an hyperplane; we say that _original varialbes_ $x$ are mapped to the
_features_ $\phi(x)$ (_feature extraction_). The parameter $w_0$ allows for any
fixed offset in the data and is called the _bias_ parameter. It is convenient to
define an additional dummy basis function $\phi_0(x)=1$ for any x, so that we
have a bias and we can write:

$$y(x, W) = W^T \phi(X)$$

where $W = (w_0, ..., w_{M-1})^T$ and $\phi = (\phi_0, ..., \phi_{M-1})^T$ so
the overall matrix size is $(M \times 1)^T \cdot (M \times 1) = (1 \times 1)$.
By using nonlinear basis functions, we allow the function $y(x, W)$ to be a
non-linear function of the input vector $x$. Depending of $\phi(x)$ base we have
different properties. Choosing a good basis is a form of pre-processing, and is
where knowledge about the model enters the model. Example functions are:

- _polynomial regression_: $\phi_j (x) = x_j$

- _gaussian_: $\phi_j (x) = exp(- \frac{(x_j - \mu_j)^2}{2 s^2})$

- _sigmoidal_: $\phi_j (x) = \sigma (\frac{x_j - \mu_j}{s})$

- _products_ with a switch: $\phi_j(x) = \sigma(\cdot) x$

It is mandatory that there functions are continuous, so that we can optimize
them. $\mu_j$ governs the location of the basis function, $s$ its scale;
$\sigma(a) = \frac{1}{(1+e^{-a})}$ is the logistic sigmoid. Since $tanh(a) =
2\sigma(2a) - 1$, combinations of sigmoids are also combinations of tanh
functions. Other options: Fourier bases, splines, wavelets.

A polynomial basis is said to be "global": a global basis function does not die
down as $x$ gets large, and changing a weight affects the whole curve across the
domain and outside the edges of the training data. In the gaussian case,
intuitively we are changing the value when it is close to the mean, which is a
sort of "activation function"; the gaussian is "local", leaving far-away regions
undisturbed. The sigmoidal behaves similarly to an "if then" statement.

We may see different trends depending on the choice of basis. A trend that
reverses when groups are taken into account is known as _Simpson's paradox_.

To choose a basis:

1. Look at the data before choosing: groups, thresholds, curvature, interactions

2. Each family of bias functions makes a different aspect visible to the model

  - _linear_: global trends, easy to interpret
  - _polynomial_: curvature and interactions between inputs
  - _sigmoid_: thresholds: regimes, groups and saturation
  - _gaussian_: local structure around chosen centres
  - _products with a switch_: a local slope in each regime

3. Bases can be combined: the design matrix is just a set of columns

4. A basis that matches the structure of the data needs fewer parameters and is
   easier to interpret

5. Data-dependent choices (centers, thresholds, K, s) are hyperparameters: fit
   them on the training folds only, and compare by cross-validation.

## Probabilistic Model of the Targets

We assume that the target $t$ is given by a deterministic function $y(x, w)$
plus additive Gaussian noise:

$$t = y(x, w) + \epsilon$$

where $\epsilon$ is a zero-mean Gaussian random variable with precision (inverse
veriance) $\beta$:

$$\epsilon \sim N(0, \beta^{-1})$$

So the probability of $t$ behaves like a Gaussian shifted by the mean value of
$y(X, W)$:

$$p(t | X, W, \beta) =  y(X, W) + N(0, \beta^{-1}) = N(t | y(X, W), \beta^{-1})$$

The optimal prediction under squared loss (see the bias-variance section) is the
conditional mean:

$$\mathbb{E}[t | X] = \int t p(t | X, W, \beta) dt = y(X, W)$$

where $y(X, W)$ is unimodal, which may be inappropriate for some applications.

Now consider a dataset of input $X = \{x_1, ..., x_N\}$ with target values
$T=(t_1, ..., t_N)^T$, drawn independently. The probability of observing $t$
given $X, W$ and $\beta$ is the likelihood:

$$p(T | X, W, \beta) = \prod_{n=1}^N N(t_n | W^T\phi(x_n), \beta^{-1})$$

We are choosing the values $W, \beta$ to improve the probability. We now take
the logarithm:

$$\ln p(T | W, \beta) = \sum_{n-1}^N \ln N (t_n | W^T \phi(x_n), \beta^{-1})$$

$$ = \frac{N}{2}\ln \beta - \frac{N}{2} \ln (2\pi) - \beta E_D(W)$$

where the sum-of-squares error function is defined by:

$$E_D(W) = \frac{1}{2}\sum_{n=1}^N \{ t_n - W^T\phi(x_n) \}^2$$

Having written down the likelihood function, we can use maximum likelihood to
determine $w$ and $\beta$. Consider first the maximisation with respect to $W$.
The gradient of the log likelihood with respect to $W$ is:

$$\nabla_W \ln p(T | W, \beta) = \beta \sum_{n=1}^N (t_n - W^T\phi(x_i))\phi(x_i)$$

Setting the gradient to zero:

$$0 = \sum_{n=1}^N t_n \phi(x_n)^T - W^T (\sum_{n=1}^N \phi(x_n) \phi(x_n)^T)$$

Solving for $W$ we obtain:

$$W_{ML} = (\Phi^T \Phi)^{-1} \Phi^T T$$

which are known as the normal equations for the least squares problem. Here
$\Phi$ is an $N\times M$ matrix, called the design matrix, whose elements are
given by $\Phi_{nj} = \phi_j(x_n)$, so that:

$$
\mathbf{\Phi} = 
\begin{pmatrix}
\phi_0(\mathbf{x}_1) & \phi_1(\mathbf{x}_1) & \cdots & \phi_{M-1}(\mathbf{x}_1) \\
\phi_0(\mathbf{x}_2) & \phi_1(\mathbf{x}_2) & \cdots & \phi_{M-1}(\mathbf{x}_2) \\
\vdots & \vdots & \ddots & \vdots \\
\phi_0(\mathbf{x}_N) & \phi_1(\mathbf{x}_N) & \cdots & \phi_{M-1}(\mathbf{x}_N)
\end{pmatrix}.
$$

$\Phi(x_n)$ is a column vector of basis function evaluated at a single
observation of size $M\times 1$. So the overall dimension of $W_{ML}$ is $(N
\times M)^T \cdot (N \times M) \cdot (N\times M)^T \cdot (N \times 1) = (M \cdot
1)$.

The quantity:

$$\dagger{\Phi} \equiv (\Phi^T\Phi)^{-1}\Phi^T$$

is known as the _Moore-Penrose pseudo-inverse_ of $\Phi$: it generalizes the
inverse to non-square matrices. Intuition: an endomorphism is a function that
maps a point from one space to itself, such as $N\times N$ matrix; an
isomorphism is a transformation from one space to another, such as a $N \times
M$ matrix; this inverse of this transformation is the inverse $M \times N$
matrix. In general, we cannot take the inverse of a non square matrix, so we
take the inverse of a $(N \times M) \cdot (M \times N) = (N \times N)$ which is
square ($\Phi^T\Phi$). Then we multiply it by $\Phi^T$ to get a $(N \times N)
\cdot (N \times M) = (N \times M)$; using the property $(AB)^{-1} B^{-1}A^{-1}$
we see that $\dagger{\Phi} \equiv \Phi^{-1}$.

Making the bias parameter $w_0$ explicit, the error function becomes:

$$E_D(W) = \frac{1}{2}\sum_{n=1}^N (t_n - w_0 - \sum_{j=1}^{M-1} w_j \phi_j (x_n))^2$$

Setting the derivative with respect to $w_0$ to zero and solving for $w_0$ we
obtain:

$$w_0 = \bar{t} - \sum_{j=1}^{M-1} w_j \bar{\phi_j} \qquad \bar{t} = \frac{1}{N} \sum_{n=1}^N t_n \qquad \bar{\phi_j} = \frac{1}{N}\sum_{n=1}^N \phi_j(x_n)$$

The bias compensates for the difference between the average target $\bar{t}$ and
the weighted average of the basis function $w_j \bar{\phi_j}$, where $\phi_j$
is the proposed solution.

Maximising the log likelihood with respect to $\beta$ gives:

$$\frac{1}{\beta_{ML}} = \frac{1}{N} \sum_{n=1}^N (t_n - W_{ML}^T \phi(x_n))^2$$

The noise variance is the residual variance o the targets around the regression
function.

There is an hidden assumption here, which is that the error in $t = y(X, W) +
\epsilon$ follows a normal distribution, such that the mean of the error is also
a gaussian.

#### Results

In conclusion, what we did is to take the likelihood of $y(x, W)$ with gaussian
noise for $N$ samples, used the logarithm to find the sum of squares error
function, then minimized with respect to each unknown parameters $w_0$, $W$ and
$\beta^{-1}$ to find their maximum likelihood values:

- $W_{ML} = (\Phi^T \Phi)^{-1} \Phi^T T$

- $w_{0, ML} = \bar{t} - \sum_{j=1}^M w_k \bar{\phi_j}$

- $\beta^{-1}_{ML} = \frac{1}{N} \sum_{n=1}^N (t_n - W_{ML}^T \phi(x_n))^2$

## Geometry of Least Squares

We can consider a geometrical interpretation of the least-squares solution.
Consider an $N$-dimensional space whose axes are given by the $t_n$, so that $T
= (t_1, ..., t_N)^T$ is a vector in this space. Each basis function
$\Phi_j(x_n)$, evaluated at the $N$ data points, can also be represented as a
vector in the same space, denoted by $\rho_j$. Note that $\rho_j$ corresponds to
the $j^{th}$ column of $\Phi$, there are $M$ columns, whereas $\phi(x_n)$
corresponds to the $n^{th}$ row of $\Phi$. If the number $M$ of basis functions
is smaller than the number $N$ of data points, then the $M$ column vectors
$\rho_j$ (whose $n$-th entry is $\phi_j(x_n)$) will span a linear subspace $S$
of dimensionality $M$ (assuming they are linearly independent). We define $Y$ to
be an $N$-dimensional vector whose $n^{th}$ element is given by $y(x_n, W)$,
where $n=1, ..., N$. Because $Y$ is an arbitrary linear combination of the
vectors $\rho_j$, it can live anywhere in the $M$-dimensional subspace. The
sum-of-squares error is then equal (up to a factor of 1/2) to the squared
Euclidean distance between $Y$ and $T$. This the least-squares solution for $W$
corresponds to that choice of $Y$ that lies in subspace $S$ and that is closest
to $T$. Intuitively, we anticipate that this solution corresponds to the
orthogonal projection of $T$ onto the subspace $S$. This is indeed the case, as
can easily be verified by nothing that the solution for $Y$ is given by $\Phi
W_{ML}$, and then confirming that this takes the form of an orthogonal
projection.

Some numerical considerations:

- When two basis function are (nearly) collinear, $\Phi^T \Phi$ is close to
  singular and $W_{ML}$ can have huge, unstable components. This means that
  the subspace $S$ has almost-redundant direction and the model can use huge
  opposing weights.

- Never compute $(\Phi^T \Phi)^{-1}$ explicitly: solve the linear system, or
  better compute the pseudo-inverse with the QR or singular value decomposition
  (SVD) of $\Phi$. This is because tiny numerical errors get squared in
  severity, and explicitly inverting a matrix is both slower and less accurate
  than solving a system or using a matrix factorization.

- With the SVD $\Phi = U \Sigma V^T, \dagger{\Phi} = V \Sigma^{-1}U^T$, tiny
  singular values can be discarded. The problem with tiny singular values is
  that dividing by it creates an explosion in $w$. Use SVD for this.

#### Results

$Y = ( y(\vec{x}_0, W), y(\vec{x}_1, W), ..., y(\vec{x}_N, W))$ is a linear
combination of the $M$ vectors $\rho_j$ in the $M$-dimensional subspace $S$. If
$T = (t_1, t_2, ..., t_n)$ is an $N$ dimensional vector, and $M < N$, then we
can project $T$ into $S$ to get $Y$ by computing $T - Y$ which is our sum of
squares error computation.

## Sequential learning

The closed-form solution processes the whole data set at once. When the data set
is very large, or data arrive as a stream, it is worthwhile to use sequential
(or on-line) algorithms. We can apply the technique of _stochastic gradient
descent_ (SGD); if the error function is a sum over data points. $E = \sum_n
E_n$, we update the parameters after each data point:

$$W^{(\tau + 1)} = W^{(\tau)} - \eta \nabla E_n$$

where $\tau$ is the iteration number and $\eta$ the learning rate parameter.

The value of $W$ is initialized to some starting vector $W^{(0)}$. For the case
of the sum-of-squares error, $\nabla E_n = -(t_n - W^{(\tau)T}\phi(n))$, with
$\phi_n = \phi(x_n)$:

$$W^{(\tau + 1)} = W^{(\tau)} + \eta (t_n - W^{(\tau)^T} \phi_n) \phi_n$$

This is known as the _least-mean-squares_ or the LMS algorithm: move $W$ in the
direction of $\phi_n$, proportionally to the prediction error.

The value of $\nu$ needs to be chosen with care to ensure that the algorithm
converges:

- small $\eta$: smooth but slow convergence

- large $\eta$: fast at first, then the error keeps jumping around the minimum

- in practice $\nu$ is decreased over time, as in the Robbins-Monro conditions

#### Result

We can also use stochastic gradient descent to find $W_{LMS}$ instead of
optimizing the log likelihood.

## Regularized least squares

To limit over-fitting, we add a regularisation term to the error function:

$$E_D(W) + \lambda E_W(W)$$

where $\lambda$ is the regularization coefficient that controls the relative
importance of the data-dependent error $E_D(W)$ and the _regularization term_
$E_W(W)$. One of the simplest choices is the squared norm of the weights:

$$E_W(W) = \frac{1}{2} W^TW$$

which, with the sum-of-squares error, gives the total error function

$$\frac{1}{2}\sum_{n=1}^N (t_n - W^T\phi(x_n))^2 + \frac{\lambda}{2} W^TW$$

In machine learning this is called _weight decay_; in statistic, this is called
_ridge regression_ or _parameter shrinkage_.

We want to minimize this. The total error is still a _quadratic_ function of $W$;
setting the gradient to zero, and solving for $W$, we obtain:

$$-\sum_{n=1}^N (t_n - W^T \phi(x_n))\phi(x_n) + \lambda W = 0 \Rightarrow
(\lambda I + \Phi^T \Phi) W = \Phi^T T$$

and therefore:

$$W = (\lambda I + \Phi^T \Phi)^{-1}\Phi^T T$$

- for $\lambda >0, \lambda I + \Phi^T \Phi$ is _always invertible_ and well
  conditioned

- _Complex models_ can be trained on _small_ data sets without severe
  over-fitting

- The bias $w_0$ is often _excluded_ from the penalty (or the targets are
  centered)

We can consider a more general form of regulariser:

$$\frac{\lambda}{2} \sum_{j=1}^M |w_j|^q$$

- $q=2$: the quadratic regulariser (ridge)

- $q=1$ the lasso (least absolute shrinkage and selection operator

- For $q<1$ the region is not convex and optimisation becomes hard

Minimising the regularised error is equivalent (Lagrange multipliers) to
minimising $E_D(W)$ subject to $\sum_j |w_j|^q \le \nu$, for an $\nu$ that
depends on $\lambda$.

#### Result

Choose a regularizer of the family $\frac{\lambda}{2} \sum_{j=1}^M |w_j|^q$ to
limit over-fitting. This changes the $W_ML$ value to $W_{ML} = (\lambda I +
\Phi^T \Phi)^{-1} \Phi^T T$.

## Multiple outputs

We may want to predict $K > 1$ target variables, collected in a vector $T$.
This could be done by introducing a different set of basis functions for each
component of $T$, leading to multiple, independent regression problems. However,
a more interesting, and more common, approach is to use the same set of basis
function to model all of the components of the target vector so that

$$y(x, W) = W^T \phi(x)$$

where:

- $y(x, W)$ is a $K$-dimensional column vector

- $W$ is an $M\times K$ matrix of parameters

- $\phi(x)$ is an $M$-dimensional column vector with $\phi_0(x) = 1$

We assume an isotropic Gaussian conditional distribution for the target vector:

$$p(T | X, W, \beta) = N(t | W^T \phi(X), \beta^{-1}I)$$

Given inputs $x_1, ..., x_N$ and targets $t_1, ..., t_N$ collected as the rows
of the $N\times K$ matrix $T$:

$$\ln p(T | X, W,\beta) = \sum_{n=1}^N \ln N(t_n | W^T \phi(x_n), \beta^{-1}I)$$

$$ = \frac{NK}{2} \ln (\frac{\beta}{2\pi}) -\frac{\beta}{2} \sum_{n=1}^N ||t_n -
W^T \phi(x_n)||^2$$

We can maximise this function with respect to $W$, giving:

$$W_{ML} = (\Phi^T \Phi)^{-1} \Phi^T T$$

If we examine this result for each target variable $t_k$, we have:

$$w_k = (\Phi^T \Phi)^{-1}\qquad  \Phi^T T_k = \dagger{\Phi} T_k$$

where $T_k$ is an $N$-dimensional column vector with components $t_{nk}$ for
$n=1, ..., N$. Thus the solution to the regression problem decouples between the
different target variables, and we need only compute a single pseudo-inverse
matrix $\dagger{\Phi}^T$, which is shared by all of the vectors $W_k$.

The extension to general Gaussian noise distributions having arbitrary
covariance matrices is straightforward. Again, this leads to a decoupling into
$K$ independent regression problems. This result is unsurprising because the
parameters $W$ define only the mean of the Gaussian noise distribution, and we
know that the maximum likelihood solution for the mean of a multivariate
Gaussian is independent of the covariance.

## The Bias-Variance Decomposition

A very flexible model fits the training data almost perfectly; a very simple one
does not. Yet both can perform badly on new data, for different reasons. What
are these reasons, precisely? So far, the intuition has been informal: a simple
model leads to under-fitting and a complex model leads to over-fitting. The
_bias-variance decomposition_ makes it exact, splitting the expected error into
three interpretable terms. It is important because it explain why
regularisation, the number of basis functions, and later ensembles (e.g. random
forests) all work in the same way: by _trading one kind of error for another_.

A loss function $L(t, y(x))$ measures the cost of predicting $y(x)$ when the
true value is $t$. You can think of it as a matrix assigning a loss value for
each combination of $x$ and $t$, and the expected loss is the sum of all losses.

Thus, the expected loss is:

$$\mathbb{E}[L] = \int \int L(t, y(x)) p(x, t) dx dt$$

and the goals is to choose $y(x)$ so as to minimise $\mathbb{E}[L]$.

A common choice is the squared loss $L(t, y(x)) = (y(x) - t)^2$, for which
(adding and subtracting $\mathbb{E}[t | x]$ inside the square):

$$\mathbb{E}[L] = \int (y(x) - \mathbb{E}[t | x])^2 p(x) dx + \int \int
(\mathbb{E}[t | x] - t)^2 p(x, t) dx dt$$

#### Derivation

$$\{y(x) -t\}^2 = \{y(x) - \mathbb{E}[t|x] + \mathbb{E}[t|x] - t\}^2$$
$$= \{y(x) - \mathbb{E}[t|x]\}^2 + 2\{y(x) - \mathbb{E}[t | x]\} \{\mathbb{E}[t|x] - t\} + \{\mathbb{E}[t|x] - t\}^2$$

$$\int p(x, t) dt = p(x)$$

$$\int \int 2\{y(x) - \mathbb{E}[t|x]\}\{\mathbb{E}[t|x] - t\} p(x, t) dx dt$$

Rewrite the joint density as $p(x,t) = p(t|x)p(x)$. Note that
$2\{y(x)-\mathbb{E}[t|x]\}p(x)$ does not depend on $t$, so it pulls outside the
inner $t$-integral:

$$\int 2\{y(x) - \mathbb{E}[t|x]\}p(x)[\int \{ \mathbb{E}[t|x] - t\} p(t|x) dt]dx$$

Now evaluate the bracketed integral over $t$:

$$\mathbb{E}[t|x]p(t|x)dt - \int t p(t|x)dt = \mathbb{E}[t|x] \cdot 1 -
\mathbb{E}[t|x] = 0$$

Because the inner integral is $0$ for every $x$, the entire middle term is $0$.

$\square$

Let $h(x)$ be the conditional expectation, also called the _regression
function_:

$$h(x) = \mathbb{E}[t | x] = \int t p(t | x) dt$$

The expected squared loss becomes:

$$\mathbb{E}[L] = \int (y(x) - h(x))^2 p(x) dx + \int \int (h(x) -t)^2 p(x, t)
dx dt$$

- the second term does not depend on $y(x)$: it is due to the intrinsic noise in
  the data and is the minimum achievable expected loss

- The first term depends on our choice of $y(x)$, and is minimised (it becomes
  zero) by $y(x) = h(x)$

With an unlimited supply of data (and computational resources), we could find
$h(x)$ to any desired accuracy. In practice we have a data set $D$ with a finite
number $N$ of points: we do not know $h(x)$ exactly.

A thought experiment (the frequentist view of the uncertainty of $y$):

1. Imagine a large number of data sets, each of size $N$, each drawn
   independently from $p(t, x)$

2. on each data set $D$, we run our learning algorithm and obtain a prediction
   function $y(x, D)$

3. different data sets give different functions, and different values of the
   squared loss

4. the performance of the learning algorithm is assessed by averaging over this
   ensemble of data sets

For a particular data set $D$, the first term of the expected loss contains
$\{y(X; D) - h(x)\}^2$. We add and subtract the _average prediction_
$\mathbb{E}_D [y(x; D)]$ inside the braces, and then expand, we obtain:

$$(y(X; D) - h(x))^2 = \{ y(X; D) - \mathbb{E}_D[y(X;D)] + \mathbb{E}_D[y(X;D)]
-h(x) \}^2$$

$$= \{ y(X; D) - \mathbb{E}_D[y(X;D)] \}^2 + \{ \mathbb{E}_D[y(X;D)] -h(x) \}^2$$

$$+2 \{ y(X; D) - \mathbb{E}_D[y(X;D)]\} \{ \mathbb{E}_D[y(X;D)] -h(x) \}$$

We now take the expectation of this expression with respect to $D$ and note that
the final term will vanish, giving:

$$\mathbb{E}_D [\{ y(x; D) - h(x) \}^2] = \{ \mathbb{E}_D[ y(x; D) - h(x)] \}^2
+ \mathbb{E}_D[ \{ y(x; D) - \mathbb{E}_D[ y(x; D) ] \}^2 ]$$

We see that the expected squared difference between $y(x; D)$ and the regression
function $h(x)$ can be expressed as the sum of two terms. The first term, called
the squared _bias_, represents the extent to which the average prediction over
all data sets differs from the desired regression function. The second term.
called the _variance_, measures the extent to which the solutions for individual
data sets vary around their average, and hence this measures the extent to which
the function $y(x; D)$ is sensitive to the particular choice of data set.

Substituting back into the expected loss:

$$expected\ loss = (bias)^2 + variance + noise$$

where

$$(bias)^2 = \int \{ \mathbb{E}_D[y(x; D)] - h(x) \}^2 p(x) dx$$

$$variance = \int \mathbb{E}_D[ \{ y(x; D) - \mathbb{E}_D [y(x; D)] \}^2 ] p(x)dx$$

$$noise = \int \{ h(x) - t \}^2 p(x, t) dx dt$$

- _bias_: how far the average prediction is from the truth; high when hypothesis
  space is too limited

- _variance_: how much individual fits very around their average; high when
  small changes in the data cause large changes in the fit

- _noise_: a property of the data, not of the model; no model can remove it

Our goals is to minimize the expected loss, which we have decomposed into the
sum of a (squared) bias, a variance, and a constant noise term.

The average prediction is estimated from the $L$ fits:

$$\bar{y} (x) = \frac{1}{L} \sum_{j=1}^L y^{(l)}(x)$$

and, replacing the integrals with averages over $N$ points $x_1, ..., x_N$:

$$(bias)^2 = \frac{1}{N} \sum_{n=1}^N \{ \bar{y}(x_n) - h(x_n) \}^2$$

$$variance = \frac{1}{N}\sum_{n=1}^N \frac{1}{L}\sum_{l=1}^L \{ y^{(l)}(x_n) - \bar{y}(x_n) \}^2$$

where the integral over $x$ weighted by the distribution $p(x)$ is approximated
by a finite sum over data points drawn from that distribution. Note that this
requires knowing $h$ and having many independent data sets: it is a tool
to _understand_ learning algorithms, not to train them.

When we do not know $h$, then we can measure samples for $x$ to find a function
$h(x)$, which we assume have a gaussian error, so we are measuring $t = h(x) +
N(0, \sigma^2)$. What we do is to calculate the mean of $t$ which is the same as
the mean of $h(x)$. We should do the same for points close to $x$.

We can quantify how increasing the regularizer or basis trades bias and
variance. The model with the optimal predictive capability is the one that leads
to the best balance between bias and variance.

In the example of the Iris dataset, we have very different results based on the
basis of choice:

- The unregularised cubit bias ($M = 20, N = 30$) has an enormous variance
  (2.27): each training set gives a completely different fit

- Ridge with $\lambda = 3$ cuts the variance to 0.022, paying only a little of
  bias: the total drops from 2.39 to 0.107

- The quadratic basis has lower bias than the linear one, but its extra variance
  makes it worse overall with only 30 flowers

- The switch $\times$ linear basis has both the lowest bias and a low variance
  (total 0.083): a basis that matches the structure of the data is the best way
  to beat the trade-off

A.though the bias-variance decomposition may provide some interesing insights
into the model complexity issue from a frequentist perspective, it is of limited
practical value, because the bias-variance decomposition is based on averages
with respect to ensembles of data set, whereas in practice we have only the
single observed data set. If we had a large number of independent training sets
of a given size, we would be better off combining them into a single large
training set, which of course would reduce the level of over-fitting for a given
model complexity.

#### Result

We introduce the _loss function_ $L(t, y(x))$, usually the squared loss $(y(t)-t)^2$. With $h(x) = \mathbb{E}[t|x]$, we showed that the expected loss is:

$$\mathbb{E}[L] = \int (y(x) - h(x))^2 p(x)dx + \int \int (h(x) - t)^2 p(x, t)
dx dt$$

If we have $M$ datasets, each of size $N$, we can calculate the expected loss
for a particular dataset $D$:

$$\int \{\mathbb{E}_D[y(X; D) - h(x)]\}^2 p(x)dx + \int \mathbb{E}_D[\{y(X; D) - \mathbb{E}_D[y(X; D)]\}^2]p(x)dx + \int \{h(x) - t\}^2 p(x, t)dx dt$$

The three terms of this last equation represent respectively $(bias)^2$,
_variance_ and _noise_. We can calculate these over all $L$ datasets:

$$(bias)^2 = \frac{1}{N} \sum_{n=1}^N \{ \bar{y}(x_n) - h(x_n) \}^2 \qquad
variance = \frac{1}{N}\sum_{n=1}^N \frac{1}{L}\sum_{l=1}^L \{ y^{(l)}(x_n) -
\bar{y}(x_n) \}^2$$

This can be used to understand how different hyperparameters of the model trade
bias and variance. The model with the optimal predictive capability is the one
that leads to the best balance between bias and variance (minimise $(bias)^2 +
variance$).

## Bayesian Linear Regression

We can use bayesian treatment to estimate a full distribution over $W$. This
allows us to use a measure of confidence (unlike maximum likelihood).

The likelihood $p(T  | W)$ is the exponential of a quadratic function of $W$:
the conjugate prior is a Gaussian

$$p(W) = N(W | m_0, S_0)$$

for some mean $m_0$ and covariance $S_0$ (we treat $\beta$ as known).

Using Bayes' theorem for Gaussian variables, the posterior is also Gaussian:

$$p(W | T) = N(W | m_N, S_N) \qquad m_N = S_N(S_0^{-1} m_0 + \beta \Phi^T T)
\qquad S_N^{-1} = S_0^{-1} + \beta \Phi^T \Phi$$

so the posterior is a Gaussian, and its mode coincides with its mean $W_{MAP} =
m_N$. For an infinitely broad prior $(S_0 = \alpha^{-1} I, \alpha \rightarrow 0), m_N \rightarrow W_{ML}$. With $N=0$ data points, the posterior is the prior.

Specifically, consider the zero-mean isotropic prior $p(W | \alpha) = N(W | 0,
\alpha^{-1} I)$. Then $m_N$ and $S_N$ become the following:

$$m_N = \beta S_N \Phi^T T  \qquad S_N^{-1} = \alpha I + \beta \Phi^T \Phi$$

The log of the posterior is:

$$\ln p(W | T) = - \frac{\beta}{2} \sum_{n=1}^N (t_n - W^T \phi(x_n))^2 -
\frac{\alpha}{2} W^T W + const$$

Maximisation of this posterior distribution with respect to $w$ is therefore
equivalent to the minimization of the sum-of-squares error function with the
addition of a quadratic regularization term, with regularization term
$\lambda / 2 W^T W$ and $\lambda = \alpha / \beta$.

So the sequential learning looks like this:

1. Prior $N(m_0, S_0)$

2. Observe $(x_1, t_1)$

3. Posterior $N(m_1, S_1)$

4. observe $(x_2, t_2)$

5. Posterior $N(m_2, S_2)$

6. ...

Update formula:

$$S_N^{-1} = S_{N-1}^{-1} + \beta \Phi_N \Phi^T_N \qquad m_N = S_N (S_{N-1}^{-1} m_{N-1} + \beta \Phi_N t_N)$$

For a new input $x$ we integrate over the posterior:

$$p(t | X, T) = \int p(t | X, W) p(W |T) dw = N(t | m_N^T \phi(x), \sigma_N^2 (x))$$

$$\sigma_N^2 (x) = \frac{1}{\beta} + \phi(x)^T S_N \phi(x)$$

#### Result

We can use bias curve fitting for regression, which automatically adds a
regularizer. We can iteratively update the parameters as new data arrives.

# Linear Models for Classification

From a mathematical point of view, classification is a special case of
regression: we want to map a datapoint in an integer instead of a real.

The goal of _classification_ is to take an input vector $x$ and assign it to one
of $K$ discrete classes $C_1, ..., C_K$. In the most common scenario the classes
are _disjoint_: each input belongs to one and only one class. The input space is
divided into _decision regions_ $R_1, ..., R_K$, one per class. The boundaries
between the regions are called _decision boundaries_ or _decision surfaces_.

We are considering decision surfaces as linear function of the input $x$: they
are $(D-1)$-dimensional hyperplanes within the $D$-dimensional input space. Data
sets whose classes can be separates exactly by linear decision surfaces are said
to be _linearly separable_.

### Generalised linear models

We need predictions that are labels or probabilities, so the linear function is
wrapped in a fixed non-linear _activation function_ $f$:

$$y(x) = f(W^T X + w_0)$$

The decision surface $y(x) = const$ corresponds to $W^TX + w_0 = const$: it is
linear in $x$ even if $f$ is not. Unlike in regression, the model is _no longer
linear in the parameters_ $W$, because of $f$.

There are different ways to build a classifier:

1. _Discriminant function_: maps $x$ directly to a class; no probabilities

2. _Generative model_: learn how each class generates the data $p(x | C_k)$ and
   $p(C_k)$, then apply Bayes' theorem

3. _Discriminative model_: learn the posterior $p(C_k, x)$ directly

With the posterior we can also reject doubtful inputs, use different costs for
different errors, and correct for changed class frequencies.

### Representing the target

Labels must be turned into numbers. The convention depends on the method:

- binary: $t\in \{ 0, 1 \}$, with $t = 1$ to $C_1$; used by probabilistic models

- signed: $y \in \{ -1, + 1 \}$, with $t = + 1$ for $C_1$; used by perceptron

- 1-of-k: $T \in \{ 0, 1 \}^K$, only $t_k = 1$ for $C_k$; used by $K > 2$
  classes

## Discrimant functions

The simplest linear discrimination function takes a linear function of the
input vector:

$$y(x) = W^T X + w_0$$

where $W$ is the _weight vector_ and $w_0$ is the _bias_ (not in the statistical
sense seen before).

#### Decision rule

Thus, our decision rule is the following: assign $x$ to $C_1$ if $y(x) \ge 0$,
and to $C_2$ otherwise.

The decision boundary is defined by $y(x) = 0$: a $(D-1)$-dimensional
hyperplane. The quantity $-w_0$ acts as a _threshold_: $x$ belongs to $C_1$ when
the weighted sum $W^T X$ is at least $-w_0$.

#### Geometrical interpretation

We can give a geometrical interpretation to this. Take two points $x_A$ and
$x_B$ on the decision surface, so that $y(x_A) = y(x_B) = 0$. Then:

$$0 = y(x_A) - y(x_B) = (W^T x_A + w_0) - (W^T x_B + W_0) = W^T(x_A - x_B)$$

The vector $x_A - x_B$ lies in the surface, and it is arbitrary. Since $W^T(x_A
- x_B) = 0$, $W$ is _orthogonal to every vector lying in the decision surface_.
Thus, $W$ determines the _orientation_ of the decision surface, while $w_0$
determines its _location_.

- $\| w \| = \sqrt{\sum_i w_i^2}$ is the length of $w$

- The inner product is a scalar, $W^T x = \| W \| \| X\| \cos \theta$ which
  tells how much $X$ points in the direction of $W$.

- Dividing by $\| W \|$ we get the (signed) length of the _projection_ of $x$ on
  the direction of $W$:

$$\frac{W^T X}{\| W \|} = \| X \| \cos \theta$$

From the origin. If $x$ is on the surface, then $y(x) = W^T X + w_0 = 0$,
meaning $W^T x = -w_0$, so its projection on $W$ is (projection of $a$ onto $b$
is $\frac{a\cdot b}{\|b\|} = \|a\| \cos \theta$):

$$\frac{W^TX}{\|W\|} = -\frac{w_0}{\|W\|}$$

For any point $x$. Let $x_{\bot}$ be its orthogonal projection on the surface:

$$x = x_{\bot} + r \frac{W}{\|W\|}$$

Multiply by $W^T$ and add $w_0$:

$$W^T X + w_0 = W^T x_{\bot} + w_0 + r \frac{W^TW}{\|W\|} \implies r = \frac{y(x)}{\|W\|}$$

$$W^T x_{\bot} + w_0 = 0 \qquad W^TX + w_0 = y(x) \qquad \frac{W^T W}{\|W\|} =
\frac{\|W\| \|W\| \cos 0}{\|W\|} = \|W\|$$

To classify, we can check if the distance between a point and the hyperplane is
positive or negative. Now, it is sometimes convenient to use a more compact
notation in which we introduce an additional dummy "input" value $x_0 = 1$ and
we define $\tilde{W} = (w_0, W)^T$ and $\tilde{X} = (x_0, X)^T$ so that:

$$y(x) = \tilde{W}^T \tilde{X}$$

In this case, the decision surfaces are $D$-dimensional hyperplanes passing
through the origin of the $(D+1)$-dimensional expanded input space.

### Multiple classes

Now consider the extension of linear discriminants to $K > 2$ classes. We might
be tempted to build a $K$-class discriminant by combining a number of two-class
discriminant functions. Howver, this leads to some serious difficulties.

Consider the use of $K-1$ classifiers each of which solves a two-class problem
of separating points in a particular class $C_k$ from points not in that class.
This is known as a _one-versus-the-rest_ classifier.

- _one-versus-the-rest_: Train one classifier per class ($K-1$ are enough), each
  separating the points of $C_k$ from all the others. A problem is that a point
  can be claimed by several classifiers, or by none.

- _one-versus-one_: train $K(K-1)/2$ classifiers, one for each pair of classes;
  classify by majority of votes.

- _A single K-class machine_: has no ambiguous region (see next)

#### Least squares classification

We avoid ambiguity with a single discriminant made of $K$ _linear functions_:

$$y_k(x) = W^T_k X + w_{k0} \qquad k = 1, ..., K$$

and assigning $X$ to class $C_k$ if $y_k(X) > y_j(X)$ for all $j \ne k$: _the
largest score wins_. The decision boundary between $C_k$ and $C_j$ is given by
$y_k(X) - y_j(X)$, i.e. by the hyperplane:

$$(w_k - w_j)^T X + (w_{k0} - w_{j0}) = 0$$

which has the same form (and the same geometry) as the two-class case.

- Only the _differences_ between the weight vectors matter: adding the same vector
  to all the $w_k$ does not change the decisions

- For $K=2$ we recover a single function $y(x) = y_1(x) - y_2(x)$

#### The decision regions are convex

Claim: if $x_A$ and $x_B$ lie in $R_k$, every point of the segment
between them,

$$\hat{x} = \lambda x_A + (1 - \lambda) x_B\qquad 0 \le \lambda \le 1$$

also lies in $R_k$.

#### Proof

By property of linearity of $y(x)$, for every class $j$:

$$y_j(\hat{x}) = \lambda y_j (x_A) + (1 - \lambda) y_j (x_B)$$

Assumption: both points are in $R_k: y_k(x_A) > y_j(x_A)$ and $y_k(x_B) > y_j
(x_B)$ for all $j \ne k$. $\lambda \ge 0$ and $1 - \lambda \ge 0$ (with at least
one > 0).

By multiplying and adding gives:

$$\lambda y_k(x_A) + (1 - \lambda) y_k(x_B) > \lambda y_j(x_A) + (1-\lambda) y_j
(x_B)$$

By linearity, that is:

$$y_k(\hat{x}) > y_j(\hat{x})\ \forall j \ne k \implies \hat{x} \in R_k$$

The regions are therefore _connected and convex_: a linear machine cannot
represent a class made of two separate groups, or a class that surrounds another
one (unless we change the features).

$$\square$$

## Least squares for classification

We know how to fit linear functions to targets: least squares. Each class $C_k$
has its own linear model, $y_k(x) = W_k^T X + w_{k0}$, and we group them
together:

$$y(x) = \tilde{W}^T \tilde{X}$$

where column $k$ of the $(D + 1)\times K$ matrix $\tilde{W}$ is $\tilde{w_k} =
(w_{k0}, w_k^T)^T$. The targets are the 1-of-K vectors $t_n$.

Least squares approximates the conditional mean $\mathbb{E}[T | X]$. With 1-of-K
targets:

$$\mathbb{E}[t_k | X] = 1 \cdot p(C_k | X) + 0 \cdot (1 - p(C_k | X)) = p(C_k |
X)$$

so $y_k(X)$ should approximate the posterior probability of the class.

Given $\{x_n, t_n\}_{n=1}^N$, let $\tilde{X}$ be the $N \times (D + 1)$ matrix
with rows $\tilde{x}_n^T$, and $T$ the $N \times K$ matrix with rows $t_n^T$.
The sum-of-squares error is:

$$E_D(\tilde{W}) = \frac{1}{2} \sum_{n=1}^N \| \tilde{W}^T \tilde{x}_n - t_n \|^2 = \frac{1}{2}Tr \{ (\tilde{X} \tilde{W} - T)^T (\tilde{X} \tilde{W} - T) \}$$

The trace (sum of the diagonal elements) adds up, over the classes, the squared
normals of the columns of the residual matrix. Setting the derivative with
respect to $\tilde{W}$ to zero:

$$\nabla_{\tilde{W}}E_D = \tilde{X}^T (\tilde{X} \tilde{W} - T) = 0 \Rightarrow
\tilde{X}^T \tilde{X} \tilde{W} = \tilde{X}^T T$$

$$\tilde{W} = (\tilde{X}^T \tilde{X})^{-1}\tilde{X}^T T = \dagger{\tilde{X}}T$$

Which is a _closed-form_ solution, as seen with $\dagger{\Phi}$ in linear
regression.

#### Are the outputs probabilities?

_Property_: If all the training targets satisfy a linear constraint $a^T t_n + b = 0$, then
the predictions satisfy it too, for any $x: a^T y(x) + b = 0$.

_Proof_: The constraint says $Ta = -b1$, where $1$ is a vector of $N$ ones. Then

$$y(x)^T a = \tilde{x}^T \tilde{\dagger{X}} Ta = -b\tilde{x}^T \tilde{\dagger{X}}1$$

$\tilde{\dagger{X}}1$ is the least-squares fit of a constant target $1$. The
first column of $\tilde{X}$ is $1$, so the fit is exact, with bias $1$ an all
the other weights $0: \tilde{\dagger{X}} 1 = (1, 0, ..., 0)^T$. Therefore
$\tilde{x}^T \dagger{\tilde{X}} 1 = 1$ and $a^T y(x) = -b\ \square$.

- With 1-of-K targets ($a=1, b=-1$) the outputs always _sum to one_: $\sum_k
  y_k(x) = 1$

- But nothing forces each $y_k(x)$ to lie in $(0, 1)$

### Why does least squares fail

In some cases, least square does not work well. For example, suppose we have two
clusters of data which are linearly separable and are fitted well. If we add a
third big cluster of the same class as one of the others, but far away, then the
least square would try to stay closer to the new data, and potentially mislable
some points.

Least squares is maximum likelihood under the assumption of _Gaussian_ noise on
the targets. Binary target vectors have a distribution that is far from
Gaussian.

What we can do is to:

- change the criterion: look for a good boundary directly (Fisher's
  discriminant, perceptron)

- Change the probabilistic mode: use distributions suited for these problems

## Fisher's Linear Discriminant

### Classification as Dimensionality Reduction

Look at a two-class linear classifier as a projection followed by a threshold:

$$y = W^T X \qquad x\in C_1\ if\ y \ge -w_0, \qquad x\in C_2\ otherwise$$

Going from $D$ dimensions to one loses information: classes that are well
separated in $\mathbb{R}^D$ may overlap on the line. Fisher's idea (1936) is to
choose the direction of $W$ for which the projected classes are as separated as
possible.

#### First Attempt: Separate the Means

Let $N_1$ points be in $C_1$ and $N_2$ in $C_2$. The class mean are:

$$m_1 = \frac{1}{N_1} \sum_{n\in C_1} x_n \qquad m_2 = \frac{1}{N_2} \sum_{n\in
C_2} x_n$$

and their projections are $m_k = W^T m_k$. We could maximise

$$m_1 - m_2 = W^T(m_1 - m_2)$$

This can be made arbitrarily large by scaling $W$, so we impose $W^T W = 1$.
With a Lagrange multiplier:

$$\nabla_w[W^T (m_1 - m_2) + \lambda (1 - W^T W)] = (m_1 - m_2) - 2\lambda W = 0
\implies W \propto m_1 - m_2$$

_Project on the line that joins the two means_. The decision boundary is
orthogonal to it.

#### Fisher's Criterion

We want a _large distance between_ the projected means, and a _small spread
within_ each class.

_Within-class variance_: With $y_n = W^T x_n$, the spread of class $k$ is

$$s_k^2 = \sum_{n\in C_k} \sum_{n\in C_k} (y_n - m_k)^2$$

and the total is $s_1^2 + s_2^2$.

_Between-class variance_: the squared distance of the projected means:

$$(m_1 - m_2)^2$$

_The Fisher criterion_:

$$J(W) = \frac{(m_1 - m_2)^2}{s_1^2 + s_2^2}$$

to be _maximised_ with respect to $W$. $J$ does not change if we rescale $W$:
only the _direction_ matters, and no constraint is needed.

- _Numerator_: Since $m_1 - m_2 = W^T (m_1 - m_2)$

$$(m_1 - m_2)^2 = W^T (m_1 - m_2)(m_1 - m_2)^T W = W^T S_B W$$

- _Denominator_: Since $y_n - m_k = W^T (x_n - m_k)$,

$$s_1^2 + s_2^2 = W^T[ \sum_{n\in C_1} (x_n - m_1)(x_n - m_1)^T + \sum_{n\in C_2} (x_n - m_2) (x_n - m_2)^T ] W = W^T S_WW$$

Therefore:

$$J(W) = \frac{W^T S_B W}{W^T S_W W}$$

where $S_B$ is the _between-class_ and the $S_W$ the _within-class_ covariance
matrix (up to a factor $N$).

Use $\nabla_w (W^T S W) = 2SW$ (for symmetric $S$) and the quotient rule:

$$\nabla J = \frac{2S_B W (W^T S_W W) - 2S^WW(W^T S_BW)}{(W^T S_W W)^2} = 0
\Rightarrow (W^T S_B W)S_W W = (W^T S_W W)S_B W$$

Now look at the direction of $S_B W$:

$$S_B W = (m_1 - m_2) (m_1 - m_2)^T W \propto m_1 - m_2$$

We only need the direction of $W$, so we can drop all the scalars: $S_W W
\propto m_1 - m_2$, i.e.:

$$w \propto S_W^{-1}(m_1 - m_2)$$

- $S_W^{-1}$ _corrects_ the line of the means, penalising the directions in
  which the classes are spread

- if $S_W \propto I$ (round classes), we go back to $W \propto m_1 - m_2$

### Choosing the Threshold

Fisher's criterion gives a _direction_, not yet a classifier. To obtain one we
need the threshold $-w_0$ on the projected values:

- _halfway_ between the projected means, $-w_0 = \frac{1}{2}(m_1 + m_2)$:
  simple, good when the classes have similar sizes and spreads

- _model the projected classes_: fit a 1-$D$ Gaussian to $p(y | C_k)$ by maximum
  likelihood, and put the threshold where the two posteriors are equal. The
  projection is a sum of many terms, so by the central limit theorem a Gaussian
  is often reasonable

- _Validation data_: choose the value that minimises the errors, or their cost

Note that, for this reason, Fisher's method is, strictly speaking, not a
discriminant but a way to choose a good one-dimensional _feature_ using the
labels.

#### Fisher's Discriminant is also least squares

Use least squares with the _special targets_ $t_n = N / N_1$ for $C_1$ and $t_n
= -N / N_2$ for $C_2$, so that $\sum_n t_n = 0$. Minimise $E = \frac{1}{2}
\sum_n (W^T X_n + w_0 - t_n)^2$:

1. $\partial E / \partial w_0 = 0$ gives $w_0 = -W^T m$, where $m = \frac{1}{N}
   (N_1 m_1 + N_2 m_2)$ is the overall mean

2. $\nabla_W E = \sum_n (W^T X_N + w_0 - t_n) X_N = 0$ becomes, substituting
   $w_0$,

$$(S_W + \frac{N_1 N_2}{N}S_B)W = \sum_n t_n X_n = N(m_1 - m_2)$$

3. Since $S_B W$ is in the direction of $m_1 - m_2$, we have again $W \propto
   S_W^{-1} (m_1 - m_2)$

As a consequence:

- For _two_ classes, least squares finds Fisher's direction, plus a threshold:
  decide $C_1$ if $W^T(X- m) > 0$

- Fisher's method inherits the _sensitivity to far-away points_ of least squares

#### More than two classes: A supervised Projection

Project on several directions, the columns of $W$, with:

$$S_W = \sum_k \sum_{n\in C_k} (x_n - m_k)(x_n - m_k)^T$$

$$S_B = \sum_k N_k (m_k - m) (m_k - m)^T$$

The criterion:

$$J(W) = Tr\{(W^T S_W W)^{-1}(W^T S_B W)\}$$

is maximised by the _eigenvectors_ of $S_W^{-1} S_B$ with the largest
eigenvalues.

- $S_B$ has rank at most $K-1$ (the $K$ means are tied by $m$): _at most $K-1$
  useful directions_

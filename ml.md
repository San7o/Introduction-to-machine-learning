
# A Mathematical background

We cannot begin our discussion without first having a decent background in
calculus, linear algebra, probability and statistics, among other things — sorry.
Fortunately, I have prepared some notes for you to study or revise the most
fundamental concepts that you should know about. Feel free to skip this chapter
if you already grasp these topics (nerd!).

## Foundations of mathematics

Just to warm up a bit.

### Set theory

Let's start from the very foundation of math (the standard one according to the
ZFC framework): set theory. A _set_ is a primitive notion, that is: it can only
described in terms of its properties. We can define a set with three approaches:

- by listing its elements (extensional): $A = \{2, 4, 6, 8\}$
- by stating a defining property (intensional): $A = \{x : P(x)\}$
- by enumeration: a rule generating elements one by one, e.g. $A=\{1, 2, 3,
  ...\}$

Some basic terminology now. We call the _empty set_ $\emptyset$ as the set such
that for any $x$, $x \notin \emptyset$. A _singleton_ is a set with a single
value. A _subset_ is defined in terms of $\in$:

$$A \subseteq B \iff  x, (x \in A \Rightarrow x \in B) $$

Some notable sets that you will find often:

- _Natural numbers_ $\mathbb{N}$: defined inductively (Peano)

- _Integers_ $\mathbb{Z}$

- _Rational numbers_ $\mathbb{Q}$

- _Real numbers_ $\mathbb{R}$ (informal description): all numbers expressible as
  a (possibly infinite, non-repeating) decimal expansion; $\mathbb{R}$ also
  contains the irrationals which cannot be written as $p/q$

Note that:

$$\mathbb{N} \subseteq \mathbb{Z} \subseteq \mathbb{Q} \subseteq \mathbb{R}
\subseteq{C}$$

There are several operations on sets. The membership operator $\in$ as in $x \in
A$ means "x is an element of A", while $x \notin A$ is its negation. We can
define basic pointwise operations in terms of membership:

- union: $A \cup B = \{ x: x\in A \lor x\in B \}$
- intersection: $A \cap B = \{ x: x\in A \land x\in B \}$
- difference: $A \slash B = \{ x: x\in A \land x\notin B \}$
- complement: $A^C = \{x\in A: x\notin A \}$
- cartesian prodict: $A \times B = \{(a, b): a\in A \land b\in B\}$

### Relations

Let $A$ and $B$ be sets. A _binary relation_ $R$ from $A$ ro $B$ is any subset
of the Cartesian product $A \times B$:

$$R \subseteq A \times B$$

- if $(a, b)\in R$, we say that $a$ is related to $b$ by $R$, often written as
  $aRb$
- if $(a, b)\notin R$, they are not related

A relation $R$ on $A$ is an equivalence relation if it satisfies, for all $a, b,
c\in A$ the following conditions:

- _reflective_: $a\ R\ a$
- _symmetric_: $a\ R\ b \Rightarrow b\ R\ a$
- _transitive_: $a\ R\ b \land b\ R\ c \Rightarrow a\ R\ c$

The _equivalence classes_ of a R partition A is defined as:

$$A / R = \{[x]: x\in A\}$$

A relation $R$ on $A$ is a _partial order_ if it satisfies, for all $a, b, c\in
A$:

- reflective: $a\ R\ a$
- antisymmetric: $a\ R\ b \land b\ R\ a \Rightarrow a = b$
- transitive: $a\ R\ b \land b\ R\ c \Rightarrow a\ R\ c$

A set $A$ equipped with a partial order is a _partially ordered set_ (poset),
usually written $(A, \le )$.

_Total_ (linear) order is a partial order where every pair is comparable.

$$\forall a, b\in A,\ a\ R\ b \lor \ b\ R\ a$$

### Functions

A _function_ $f$ from $A$ to $B$, written $f: A\rightarrow B$, is a relation
$f\subseteq A\times B$ such that:

$$\forall a\in A, \exists !\ b\in B\ such\ that\ (a, b)\in f$$

Where $A$ is the _domain_, $B$ is the _codomain_. The _image_ (or range) is
$f(A) = \{f(a): a\in A\} \subseteq B$. In other words, a function is a
particular relation mapping an element in a domain to another element in a
codomain: every $a\in A$ must have the same $b\in B$.

Now the three famous characterization of functions which I always forget:

- A function $f$ is called _injective_ if $\forall a_1, a_2 \in A, f(a_1) =
  f(a_2) \Rightarrow a_1 = a_2$
- A function is _surjective_ if $\forall b \in B, \exists a\in A$ such that
  $f(a)=b$.
- If $f$ is both injective and _surjective_, the relation is a bijection and has
  a well-defined _inverse_ $f^{-1}$.

### Cardinality

The sets $A, B$ have the same _cardinality_, written $|A| = |B|$, if there
exists a bijection $f: A\rightarrow B$. $A$ is _finite_ with $|A| = n$ if there
is a bijection $f:\{1, ..., n\}\rightarrow A$; $|\emptyset|=0$. $A$ is
_infinite_ if it is not finite.

A set $A$ is _countable_ if it is finite, or if there exists a bijection $f:
\mathbb{N} \rightarrow A$ (in which case $A$ is countably infinite).

A set is _uncountable_ if it is infinite and not countable: no bijection with
$\mathbb{N}$ exists. Because of Cantor's diagonal argument, $|\mathbb{N}| \neq
|\mathbb{R}|$.

Looking at our beloved sets:

- $\mathbb{N}$ is countable: this can be trivially demonstrated (the identity
  map), hence $|\mathbb{N}| = |\mathbb{N}|$
- $\mathbb{Z}$ is countable: list +1, -1, +2, -1... with the bijection $f(x) =
  x$ if x is even or $-x$ if it is odd. Hence $|\mathbb{N}| = |\mathbb{Q}|$.
- $\mathbb{Q}$ is countable: proof using a space filling curve. $|\mathbb{N}| =
  |\mathbb{Q}|$.
- $\mathbb{R}$ is not countable: because of Cantor's diagonalization,
  $|\mathbb{N}| \neq |\mathbb{R}|$.

### Distance functions

A _distance function_ (or _metric_) on a set $X$ is a function:

$$d: X \times X \rightarrow \mathbb{R}$$

such that, for all $x, y, z\in X$ the following conditions hold:

1. Identity of indiscernibles: $d(x, y) = 0 \iff x = y$
2. Symmetry: $d(x, y) = d(y, x)$
3. Triangle inequality: $d(x, z) \le d(x, y) + d(y, z)$
4. Non-negativity: this is not a separate axiom, it follows form the three
   above: $0 = d(x, x) \le d(x, y) + d(y, x) = 2 d(x, y)$, so $d(x, y \ge 0)$
   always.

A set $X$ together with a metric $d$ is called a _metric space_, written $(X,
d)$.

We can define $d$ in many ways:

- Euclidean: $d(x, y) = (\sum_i (x_i - y_i)^2)^{1/2}$, "$L2$"
- Manhattan: $d(x, y) = \sum_i |x_i - y_i|$, "$L1$"
- Chebyshev: $d(x, y) = max_i |x_i - y_i|$, "$L_{\infty}$"
- Minkowsky: $d(x, y) = (\sum_i |x_i - y_i|^p)^{1/p}$
- Discrete: $d(x, y)  = 0$ if $x=y$, else 1
- Hamming: number of positions where two equal-length strings differ
- Haccard / Tanimoto: $d(A, B)=1-\frac{|A \cup B|}{A \cap B}$

Note the the $LX$ notation is used as a special case of $p$ in the Minkowsky
distance function.

### Continuous functions

Now that we have formalized distance, we can properly define a continuous
function.

Let $(X, d_x)$ and $(Y, d_y)$ be metric spaces. A function $f: X \rightarrow Y$
is _continuous_ at $x_o$ if the following holds:

$$\forall \epsilon > 0, \exists \delta > 0\ such\ that\ d_x(x, x_o) < \delta
\Rightarrow d_y(f(x), f(x_0)) < \epsilon$$

Gradient-based optimisation requires the loss function to be countinuous,
ideally differentiable, in the parameters $w$.

### Basic Combinatorics

Combinatorics is the branch of mathematics concerned with counting
the number of possible outcomes of a finite process. In probability,
counting techniques are particularly useful when outcomes are equally
likely.

#### Fundamental Counting Principle

If a procedure consists of $k$ successive steps, and step $i$ can
be performed in $n_i$ ways, then the total number of possible
outcomes is

$$N = \prod_{i=1}^{k} n_i$$

In particular, if $n$ distinct objects are arranged in a sequence, there are
$n!$ possible arrangements, where

$$n! = n(n-1)\cdots 2\cdot 1, \\ \qquad 0! = 1$$

#### Permutations

A permutation is an ordered arrangement of objects. The order in which the
objects appear matters.

Considering the permutations of $n$ distinct objects, the number of ways to
arrange all $n$ objects is

$$P_n = n!$$

Considering now the permutations of $n$ distinct objects taken $r$ at a time. If
we select and arrange $r$ objects from $n$ distinct objects, without repetition,
the number of possible arrangements is

$$
    P(n,r) = \frac{n!}{(n-r)!}, \\
    \qquad 0 \leq r \leq n.
$$

The first position has $n$ choices, the second has $n-1$, and so on, giving

$$P(n,r) = n(n-1)\cdots(n-r+1)$$

#### Combinations

A combination is a selection of objects in which order does not matter. We are
interested only in which objects are selected, not in how they are arranged.

The number of ways to select $r$ objects from $n$ distinct objects, without
repetition, is the binomial coefficient

$$
    \binom{n}{r} = \frac{n!}{r!(n-r)!}, \\
    \qquad 0 \leq r \leq n.
$$

To derive this formula, first arrange the $r$ selected objects:
there are $P(n,r)$ arrangements. Since each selection corresponds
to exactly $r!$ arrangements, we divide by $r!$:

$$
    \binom{n}{r} \\
    = \frac{P(n,r)}{r!} \\
    = \frac{n!}{r!(n-r)!}.
$$

Useful identities include:

$$
    \binom{n}{0} = \binom{n}{n} = 1,
    \qquad
    \binom{n}{r} = \binom{n}{n-r},
$$

and Pascal's identity:

$$
    \binom{n}{r}
    = \binom{n-1}{r-1} + \binom{n-1}{r}.
$$

#### Selections with Repetition

The counting formula depends on whether repetition is allowed and
whether order matters.

If each of $r$ positions can be filled by any of $n$ objects,
with repetition allowed, then

$$n^r$$

The number of ways to select $r$ objects from $n$ types, where
each type may be selected multiple times, is

$$\binom{n+r-1}{r}$$

for $n \geq 1$ and $r \geq 0$.

This is the classical _stars and bars_ result.

## Linear Algebra

Linear algebra is the study of vectors and certain rules to manipulate vectors.

### Groups

Consider a set $\mathcal{G}$ and an operation $\otimes : \mathcal{G} \times
\mathcal{G} \to \mathcal{G}$ defined on $\mathcal{G}$. Then $G := (\mathcal{G},
\otimes)$ is called a group if the following hold:

- Closure of $\mathcal{G}$ under $\otimes$:

$$\forall x,y \in \mathcal{G} : x \otimes y \in \mathcal{G}$$

- Associativity:

$$\forall x,y,z \in \mathcal{G} : (x \otimes y) \otimes z = x \otimes (y \otimes z)$$

- Neutral element:

$$\exists e \in \mathcal{G}\ \forall x \in \mathcal{G} : x \otimes e = x \text{ and } e \otimes x = x$$

- Inverse element:

$$\forall x \in \mathcal{G}\ \exists y \in \mathcal{G} : x \otimes y = e \text{ and } y \otimes x = e,$$

  where $e$ is the neutral element. We often write $x^{-1}$ to denote the inverse element of $x$.

### Vector Space

A real-valued vector space $V = (\mathcal{V}, +, \cdot)$ is a set $\mathcal{V}$ with two operations

$$+: \mathcal{V} \times \mathcal{V} \to \mathcal{V}$$
$$\cdot : \mathbb{R} \times \mathcal{V} \to \mathcal{V}$$

where

- $(\mathcal{V}, +)$ is an Abelian group.

- Distributivity:

  - $\forall \lambda \in \mathbb{R}, x,y \in \mathcal{V} : \lambda \cdot (x+y) =
    \lambda \cdot x + \lambda \cdot y$

  - $\forall \lambda,\psi \in \mathbb{R}, x \in \mathcal{V} : (\lambda+\psi)
    \cdot x = \lambda \cdot x + \psi \cdot x$

- Associativity (outer operation): $\forall \lambda,\psi \in \mathbb{R}, x \in
  \mathcal{V} : \lambda \cdot (\psi \cdot x) = (\lambda\psi) \cdot x$

- Neutral element with respect to the outer operation: $\forall x \in
  \mathcal{V} : 1 \cdot x = x$

The elements $x \in V$ are called vectors. The neutral element of $(\mathcal{V},
+)$ is the zero vector $0 = [0,\ldots,0]^\top$, and the inner operation $+$ is
called vector addition. The elements $\lambda \in \mathbb{R}$ are called scalars
and the outer operation $\cdot$ is a multiplication by scalars.

### Matrices

#### Matrix Definition

Let $m, n \in \mathbb{N}$, a real-valued $(m, n)$ _matrix_ $A$ is an $m \cdot n$
tuple of elements $a_{ij},\ i=1, ..., m,\ j=1, ..., n$ which is ordered
according to a rectangular scheme consisting of $m$ rows and $n$ columns.

By convention, $(1, n)$-matrices are called _rows_ and $(m, 1)$-matrices are
called _columns_.

$\mathbb{R}^{m\times n}$ is the set of all real-valued $(m, n)$-matrices.

#### Matrix addition

The sum of two matrices $A \in \mathbb{R}^{m\times n}$ is defined as the
element-wise sum.

#### Matrix multiplication

For matrices $A\in \mathbb{R}^{m\times n}$, $B\in \mathbb{R}^{n\times k}$, the
elements $c_{ij}$ of the product $C = AB \in \mathbb{R}^{m\times k}$ are
computed as:

$$c_{ij} = \sum_{l=1}^n a_{il}b_{lj} \qquad i=1, ..., m \qquad j=1, ..., k$$

#### Identity matrix

In $\mathbb{R}^{n\times n}$, we define the _identity matrix_ as the $n\times
n$-matrix containing 1 on the diagonal and 0 everywhere else.

#### Properties

Here are some properties of matrices:

- associativity: $\forall A \in \mathbb{R}^{m\times n},B\in \mathbb{R}^{n\times p}, C\in \mathbb{R}^{p\times q}$:

  $$(AB)C = A(BC)$$

- distributivity: $\forall A \in \mathbb{R}^{m\times n},B\in \mathbb{R}^{n\times p}, C\in \mathbb{R}^{p\times q}$:

  $$(A+B)C = AC + BC$$

  $$A(C+D) = AC + AD$$

- Multiplication with the identity matrix: $\forall A \in \mathbb{R}^{m\times n}$:

  $$I_m A = AI_n = A$$

#### Inverse matrix

Consider a square matrix $A\in \mathbb{R}^{n\times n}$. Let matrix $B\in
\mathbb{R}^{n\times n}$ have the property that $AB = I_n = BA$. $B$ is called
the _inverse_ of $A$ and is denoted by $A^{-1}$.

#### Transpose matrix

For $A\in \mathbb{R}^{m\times n}$ the matrix $B\in \mathbb{R}^{n\times m}$ with
$b_{ij} = a_{ji}$ is called the _transpose_ of A. We write $B = A^T$.

#### Symmetric matrix

A matrix $A\in \mathbb{R}^{n\times n}$ is _symmetric_ if $A=A^T$.

### Eigenvalues and Eigenvectors

Let's look at Eigenvalues and Eigenvectors now. I will use the great book
"Algebra Lineare" by Marco Abate as my reference. Eigenvectors are an important
theoretical and practical topic as they are used for some tricks in unsupervised
learning, and are often used as the preferred axis for rotations or other
transformations.

Let $T: V\rightarrow V$ be an endomorphism (a function that maps a space onto
itself) of a vector space $V$. A vector $v_0 \ne 0$ of $V$ is an eigenvector of
$T$ with respect to the _eigenvalue_ $\lambda$ if:

$$T(v_0)=\lambda v_0$$

The set of _eigenvalues_ is called the _spectrum_ of $T$. If $\lambda \in \
spectrum(T)$ then the set $V_{\lambda}$ is called _eigenspace_ and is defined as
follows:

$$V_{\lambda} = \{ v\in T\ |\ T(v)=\lambda v \}$$

Notice that from the definition of eigenvalue follows:

$$Tv_0 - \lambda v_0 = 0$$
$$(T - \lambda I)v_0 = 0$$

Therefore $T-\lambda I$ is singular (non invertible), meaning that its
determinant is 0:

$$det(T-\lambda I)=0$$

This equation provides a practical way to compute the eigenvalues. Once you have
a specific eigenvalue $\lambda$ from solving this last equation, you can
substitute it back into the definition and solve $(T - \lambda I)v = 0$ to find
the corresponding eigenspace and its eigenvectors.

## Optimization

In this section we will delve into the realm of optimization and in particular
we will look at the _Lagrange dual function_. I will be using the book "Convex
Optimization" by Stephen Boyd and Lieven Vandenberghe as my reference.

### Optimization problems

A mathematical optimization problem, or just _optimization problem_, has
the form:

$$minimize\ f_0(x)$$

subject to:

$$f_i(x)\le b_i,\ i=1, ..., m$$
$$h_i(x) = 0,\ i=1, ..., p$$

Here the vector $x=(x_1, ..., x_n)$ is the optimization variable of the problem,
the function $f_0: \mathbb{R}^n \rightarrow \mathbb{R}$ is the objective
function, the functions $f_i, h_i: \mathbb{R}^n \rightarrow \mathbb{R},\ i=1,
..., m$ are the constraint functions, and the constants $b_i, ..., b_m$ are the
limits, or bounds, of the constraints. A vector $x*$ is called optimal, or a
solution of the problem, if it has the smallest objective value among all
vectors that satisfy the constraints.

The optimal value $x*$ of the above problem, also referred to as $p*$, is
defined as:

$$x* = inf\{ f_0(x) | f_i(x) \le 0,\ i=1, ..., m,\ h_i(x)=0,\ i=1,
..., p \}$$

The optimal value for a maximization problem would be the greater value instead.

The types of optimization problems can be divided into:

- _linear programming_ where the objective and all constraint functions are
  linear meaning they satisfy the equality $f_i(\alpha x+ \beta y) = \alpha f(x)
  + \beta f(y)$ for all $x, y \in \mathbb{R}^n$ and all $\alpha, \beta \in
  \mathbb{R}$. There is no simple analytical formula for the solution of a
  linear program, but there are a variety of very effective methods including
  Dantzig's simplex method and interior-point methods.

- _convex optimization_ where the objective and constraint functions are convex
  meaning they satisfy the equation $f_i(\alpha x+ \beta y) \le \alpha f(x) +
  \beta f(y)$ for all $x, y \in \mathbb{R}^n$ and all $\alpha , \beta \in
  \mathbb{R},\ \alpha + \beta = 1, \alpha \ge 0, \beta \ge 0$. We say a function
  $f$ is _concave_ if $-f$ is convex. If just the objective function is convex
  but not the constraints, the problem is called _quasiconvex_. Similar to
  linear programming, in general there is no analytical formula for solving
  these problems, but there are effective methods to do so like interior-point
  methods. Fortunately, those are quite efficient for computers and we are able
  to solve them quickly.

- _non linear optimization_ for problems with non linear objective or
  constraints which further divides into _local_ optimization (finding a local
  best solution) or _global_ optimization which is usually slower in terms of
  computation time. There is no general efficient solution.

### The Lagrangian

Consider a minimization problem as defined above, we assume the domain
$D=\prod_{i=1}^m dom(f_i) \cap \prod_{i=1}^p dom(h_i)$ is non empty
and denote the optimal value by $p*$.

The idea is to account for the constraints by augmenting the objective
function with a weighted sum of the constraints. We define the
_Lagrangian_ $L:\ \mathbb{R}^n \times \mathbb{R}^m \times \mathbb{R}^p
\rightarrow \mathbb{R}$ as:

$$L(x, \lambda, \nu) = f_0(x) + \sum_{i=1}^m \lambda_i f_i(x) +
\sum_{i=1}^p \nu_i h_i(x)$$

We refer to $\lambda_i$ as the _Lagrange multiplier_ associated with the
i-th inequality constraint $f_i\le 0$ and $\nu_i$ as the Lagrange
multiplier associated with the i-th equality constraint $h_i(x)=0$. The
vectors $\lambda$ and $\nu$ are called the dual variables or Lagrange
multiplier vectors associated with the problem.

We define the _Lagrange dual function_ $g: \mathbb{R}^m \times
\mathbb{R}^p \rightarrow \mathbb{R}$ as the minimum value of the
Lagrangian over $x$ associated to the previous problem: for $\lambda
\in \mathbb{R}^n,\ \nu \in \mathbb{R}^p$,

$$g(\lambda , \nu) = inf_{x\in D} L(x, \lambda , \nu ) = inf_{x\in
D}(f_0(x) + \sum_{i=1}^m \lambda_i f_i(x) + \sum_{i=1}^p \nu_i
h_i(x))$$

It is easy to see that $g(\lambda , \nu)$ is the lower bound of the
optimal value $p*$, in fact the sum of $f_i(x)$ is negative and the
sum of $h_i(x)$ is zero for valid solutions, hence we are subtracting
from $f_0(x)$ and we are looking for the vectors $\lambda$ and $\nu$
that give the smaller valid value (or the greater subtraction), which
is the lower bound.

### The dual problem

We showed that $g(\lambda , \nu)$ is the lower bound of the optimal
value $p*$. But to find the optimal value we need to find the highest
lower bound. Hence, we need to maximize the dual function, meaning we need
to solve the problem:

$$maximize g(\lambda , \nu)$$

subject to:

$$\lambda \ge 0$$

This problem is called the Lagrange dual problem associated with the
original minimization problem. We refer to $(\lambda *, \nu *)$ as
dual optimal or optimal Lagrange multipliers if they are optimal for
the problem.

The Lagrange dual problem is a _convex optimization problem_, since
the objective to be maximized is concave (because "the dual function
is the point-wise infium of a family of affine functions", gl) and the
constraint is convex (indeed the constraint $f(x) < \lambda_i$ has
function $f(x)=0$ which satisfies the definition of convex).  This is
always the case whether or not the original problem (sometimes referred
to as primal problem) is convex.

### Convex optimization problems

Let's now consider convex optimization problems. A fundamental
property of convex optimization problems is that any locally optimal
point is also globally optimal, this can be proven my contradiction.

The convex optimization problem is called a quadratic program if the
objective function is convex and quadratic, and the constraint
functions are affine (linear). A quadratic program can be expressed in
the form:

$$minimize\ \frac{1}{2}x^TPx + q^Tx+r$$

subject to:

$$Gx \le h$$
$$Ax=b$$

where $P$ is a symmetric positive matrix where $x^TPx$ is always
positive.

There are many techniques to solve these kind of problems. If the problem is
unconstrained, you can use backtracking (move in steps and reduce the step size
incrementally), gradient descent, steepest descent or newton's method. If it is
also very simple, you can calculate the first and second derivatives and equal
them to 0. In equality constrained problems you can use more sophisticated
versions of the Newton step or using barriers.  In general, you can use the
interior-point method.

### Multi variable optimization

The _derivative_ of $f: \mathbb{R} \rightarrow \mathbb{R}$ at $w$ (when the
limit exists) is the slope of the tangent to the graph of $f$ at $w$"

$$f'(w) = \frac{df}{dw}(w) = \lim_{h\rightarrow 0} \frac{f(w+h) - f(w)}{h}$$

Where if $f'(w) > 0$ then $f$ increases mobing right and if $f'(w) < 0$ then $f$
decreases: the sign of $f'$ tells us which way is _downhill_. At a minimum (or
maximum) $w^*$ in the interior of the domain, $f'(w^*) = 0$ implies that $w^*$
is a _stationary point_. The second derivative test tells us if $w^*$ is a local
minimum $f'(w^*) = 0 \land f''(w^*) > 0$ or maximum $f'(w^*) = 0 \land f''(w^*)
< 0$. If we follow the tangent line of the curve, which we can find via its
derivative (or a _gradient_ in a multi-variable function), we arrive at a local
minimum from the starting point.

The _partial derivative_ of $f$ with respect to $w_i$ is the derivative obtained
by varying $w_i$ only, keeping all the other variables fixed ($e_i$ is the
$i$-th unit vector):

$$\frac{\partial f}{\partial w_i} (w) = \lim_{h\rightarrow 0} \frac{f(w_1, ...,
w_i + h, ..., w_D) - f(w)}{h} = \lim_{h \rightarrow 0} \frac{f(w+he_i) -
f(w)}{h}$$

For exmple, let $f(w_1, w_2) = w_1^2 + w_1w_2 + w_2^2 - 3w_1$, then treating
the other variables as a constant:

$$\frac{\partial f}{\partial w_1} = 2w_1 + w_2 - 3$$

$$\frac{\partial f}{\partial w_2} = w_1 + 2 w_2$$

The _gradient_ of $f$ at $w$ is the vector of its partial derivatives"

$$\nabla f(w) = (\frac{\partial f}{\partial w_1} (w), ..., \frac{\partial f}{\partial w_D} (w_D))^T$$

The rate of change of $f$ along a unit direction $u$ (also called the _symplex_
direction) is the _directional derivative_ $\nabla f(w)^T u = ||\nabla
f(w)||\cos \theta$. The gradient points in the direction of steepest descent.
$\nabla f(w)$ is orthogonal to the contour line (level set) of $f$ through $w$.

For $f(w_1, w_2) = w_1^2 + w_1w_2 + w_2^2 - 3w_1$, setting the gradient to zero
gives a system of equations:

$$
\begin{cases}
2 w_1 + w_2 = 3 \\
w_1 + 2 w_2 = 0
\end{cases}
$$

In general, for a quadratic $f$ the stationary point solves a _linear_ system.
For most loss functions, $\nabla f=0$ has no closed form (we don't know it
exactly), so we need an iterative technique.

The _Hessian_ of $f$ is the $D \times D$ matrix of its second partial
derivatives, $H_{ij} = \frac{\partial^2 f}{\partial w_i \partial w_j}$
(symmetric for smooth $f$), where $D$ is the number of dimensions i.e. the
number of variables accepted by $f$.

At a stationary point $w^*$, generalising the test on $f''$:

- all eigenvalues of $H$ positive ($H$ positive definite) implies a local
  _minimum_

- all eigenvalues negative implies a local _maximum_

- eigenvalues of both signs implies a _saddle point_ (a minimum along some
  directions, a maximum along others)

Given data $\{(x_n, t_n)\}_{n=1}^N$, fit the line $y(x) = w_0 + w_1 x$ by
minimising:

$$E(w_0, w_1) = \frac{1}{2} \sum_{n=1}^N (w_0 + w_1 x_n - t_n)^2$$

We can find the partial derivatives of this and create a system of equations:

$$\frac{\partial E}{\partial w_0} = \sum_{n=1}^N (w_0 + w_1 x_n - t_n)$$

$$\frac{\partial E}{\partial w_1} = \sum_{n=1}^N (w_0 + w_1 x_n - t_n)x_n$$

To walk downhill, we repeatedly take a small step in the direction of steepest
descent, $- \nabla f$.

$$w_{t+1} = w_t - \eta \nabla f(w_i)$$

where $\eta > 0$ is the _learning rate_. The bigger the learning rate, the
bigger the jumps. The iterative loop can stop when some criterios is met,
$||\nabla f(w_t)|| < \epsilon$.

If we don't have a closed form of the error function, we can estimate the
derivative without using the limit:

$$f'(w) \approx \frac{f(w+h) - f(w)}{h}$$


### Polynomial Curve Fitting

Given a function $f$, the derivative $f'(x)$ tells us the slope of $f$ at $x$,
that is, the direction of steepest increase. For a multivariate function $f(w)$,
the gradient $\nabla f(w)$ is the vector of partial derivatives. At a minimum,
$\nabla f(w^*)=0$.

Given data points $\{(x_n, t_n)\}_{n=1}^N$, fit a polynomial of order $M$:

$$y(x, w) = w_0 + w_1 x + w_2 x^2 + ... + w_M x^M = \sum_{j=0}^M w_j x^j$$

Error function (sum of squares):

$$E(w) = \frac{1}{2}\sum_{n=1}^N (y(x_n, w) - t_n)^2$$

To minimize this error function we can use the gradient descent approach, where:

$$w_{t+1} = w_t - \delta \nabla f(w_t)$$

$\delta$ is the learning rate. Iterating this finds $w$ that minimise $E(w)$.

## Probability Theory

In this section I will summarize the core ideas of probability theory.

### Basic Definitions

There are two main interpretations of what probability is. The first one is to
think of a probability as the frequency of a certain event occurring. If a coin
has 0.5 probability of landing heads, then we expect the coin to land heads
about half of the time. The other interpretation views probability as a quantity
of uncertainty or ignorance about something, this is more related to information
rather than repeated trials and is more general. In the coin example, it can be
interpreted so that the coin is equally likely to land heads or tails on the
next toss. This interpretation is usually referred to as the Bayesian view.

Generally, we say that _probability_ is the study of likelihood of events at
priori, while _statistic_ is the study of their likelihood at posteriori.
Probability gives us a principled language for uncertainty in both data and
model parameters.

#### Sample space

We define the _sample space_ $\Omega$ as the set of all possible outcomes of an
experiment.

#### Sigma algebra

A $\sigma$-algebra $\Sigma \subseteq 2^{\Omega}$ is a subset of the sample space
such that:

1. $\Sigma$ contains the sample space: $\Omega \in \Sigma$
2. $\Sigma$ is closed under _complement_: if $A \in \Sigma$ then $(\Omega
   \setminus A) \in \Sigma$. It follows that the empty set is in the sigma
   algebra.
3. $\Sigma$ is closed under _countable unions_: if $A_1, A_2, ... \in \Sigma$
   then $\bigcup_i A_i \in \Sigma$

Suppose we want to toss a coin. On $\Omega_C = \{H, T\}$ the $\sigma$-algebra
$\Sigma_C$ contains: $\emptyset$ (neither head nor tail), $\{H\}, \{T\}, \{H,
T\}$.

#### Probability measure

Let $\Sigma \subseteq 2^{\Omega}$ be a $\sigma$-algebra. A _probability measure_
is a function $P_r: \Sigma \rightarrow [0, 1]$ such that:

- $P$ is non negative: $P_r(A)\ge 0\ \forall A\in \Omega$
- $P$ is normalized: $P_r(\Omega)=1$
- $P$ is $\sigma$ -additive: if $A_i \cap A_j = \emptyset,\ A\in \Omega$ then
  $P_r(\cup_i A_i)=\sum_i P_r(A_i)$

#### Probability space

A _probability space_ is a tripe $(\Omega, \Sigma, P_r)$ where:

- $\Omega$ is a smaple space

- $\Sigma$ is a $\sigma$-algebra

- $P_r$ is a probability function on $\Sigma$

Let $(\Omega, \Sigma, P_r)$ be a probability space. The following properties
hold:

- For any $A \in \Sigma$, $P_r(\Omega \setminus A) = 1 - P_r(A)$

- From set theory, you can demonstrate that the following holds: $A, B \in
  \Sigma$, $P_r(A \cup B) = P_r(A) + P_r(B) - P_r(A \cap B)$

- In particular, $P_r(\emptyset ) = 0 \land A \subseteq B \Rightarrow P_r(A) \le
  P_r(B)$

Let $A, B \in \Sigma$ with $P_r(B) > 0$. The conditional probability of $A$
occurring, given that $B$ has occurred, is:

$$P_r(A|B) = \frac{P_r(A \cap B)}{P_r(B)}$$

It follows that:

- if $A$ and $B$ are _mutually exclusive_ $(A \cap B = \emptyset)$, then
  $P_r(A|B) = 0$

- if $B$ is a _precondition_ for $A$, meaning $(A \subseteq B)$, then $P_r(A
  \cap B) = P_r(A)$, so $P_r(A|B) = P_r(A) / P_r(B)$

- Two events are _independent_ if knowing that one occurred tells us nothing
  about hte probability of the other, i.e. $P_r(A|B) = P_r(A)$, or equivalently:

  $$P_r(A \cap B) = P_r(A) \times P_r(B)$$

### The two rules of probability

There are two very important rules in probability:

#### The sum rule

$$p(X) = \sum_Y p(X, Y)$$

#### The product rule

$$p(X,Y) = p(Y|X)p(X)$$

Where $p(X, Y)$ is a joint probability, meaning that it is the probability of
$X$ _and_ $Y$. $p(X|Y)$, instead, is a conditional probability, meaning the
probability of $X$ given $Y$.They are not hard to demonstrate, if you are
curious an explanation is provided in chapter 1.2 of Bishop's "Pattern
Recognition and Machine Learning" book (2006).

### Bayes Theorem

Let $P(A|H)$ be the probability of A given H, then, from the product rule, it
follows that:

  $$P(A|H)=\frac{P(A\cap H)}{P(H)},\ P(H)>0$$

The _Bayes theorem_ states:

  $$P(A_i|B)=\frac{P(B|A_i)P(A_i)}{\sum_j P(B|A_j)P(A_j)}=\frac{P(B|A_i)P(A_i)}{P(B)}$$

In the Bayesian interpretation of probability, we could state this theorem as: a
_posterior_ observation is directly proportional to the _likelihood_ times the
_prior_ observation, where:

- $p(A_i)$ is the _prior_: the belief of $A_i$, before seeing B

- $p(B|A_i)$ is the _likelihood_: how probably the B is, given $A_i$

- $p(A_i|B)$ is the _posterior_: updated belief after seeing B

- $p(B)$ is a normalizing constant (evidence)

The denominator is computed with the _law of total probability_: $P(B) = \sum_i
P(B|A_i) P(A_i)$.

### Stochastic Independence

Events $A\in \Omega$ are said to be _independent_ if:

$$P_r(A_{i1} \cap A_{i2} \cap ... \cap A_{ik}) = \prod_{j=1}^k P_r(A_{ij}) = P_r(A_{i1})\cdot P_r(A_{i2})\cdot ...\cdot P_r(A_{ik})$$

The same applies to bivaraite functions:

$$P_{X, Y}(x, y) = P_X(x)\cdot P_Y(y),\ \forall (x, y)\in R_x \times R_y$$

moreover:

$$P_{X|Y}(x|y) = P_X(x)$$
$$P_{Y|X}(y|x) = P_Y(y)$$

### Random Variable

Random variables are a mathematical formalization used to model quantities which
depend on random events, it lets us quantify random events so that we can make
probability calculations.

More formally, a random variable is a function that maps an event in a sample
space $\Omega$ to a set of outcomes in measurable space $E$, which is often
$\mathbb{R}$.

$$X:\Omega \to E$$

#### Probability of a random variable

The probability that $X$ takes on a value in a measurable set $S\subseteq E$ is
written as

$$P_r(X\in S) = P_r(\{ \omega \in \Omega \ |\ X(\omega)\in S \})$$

### Distribution Function

#### CDF

Let $X$ be a random variable on the probability space $(\Omega, \Sigma, P_r)$.
A function $F: \mathbb{R}\to [0, 1]$ is a _cumulative distribution function_
(CDF) if:

- $F$ never decreases
- $F$ is right-continuous
- $F$ always has a left-limit
- $\lim_{x\to - \infty} F(x)=0$
- $\lim_{x\to\infty} F(x)=1$

For a random variable $X$, its CDF is defined by:

$$F_x(x) = P_r(X \le x) = P_r(\{\omega | X(\omega) \le x \})$$

The distribution function describes the probability that $X$ takes a value less
than or equal to $x$. It is defined for every real-values random variable,
whether discrete or continuous.

For every $x \in \mathbb{R}$, we can consider the probability that $X$ takes
exactly the value $x$:

$$p_x(x) = P_r(X = x) = P_r(\{\omega | X(\omega ) = x\})$$

This is the _point probability_ of $X = x$. Its interpretation depends on the
type of random variable.

### Continuous and Discrete Random Variables

Now we need to discriminate two different cases of random variables, since they
behave differently in the continuous and in the discrete case. A random variable
$X$ is _continuous_ if $p_x(x) = 0$ for all real $x$, in other words: it does
not have point masses. A random variable is _discrete_ if it takes values in a
finite or countable set $S \subseteq \mathbb{R}$.

#### Discrete case (PMF)

Let $X$ be a discrete random variable, then the _probability mass function_
(PMF) $p_X: \mathbb{R} \rightarrow [0, 1]$ such that $p_X(x) = P_r(X=x), x\in
\mathbb{R}$ satisfies the following two conditions:

$$p_X(x) \ge 0$$

$$\sum_x p_X(x) = 1$$

The probability of an event involving a set $A \subseteq \mathbb{R}$ can be
calculated by summing the masses of the values in that set:

$$P_r(X\in A) = \sum_{x\in A} p_X(x)$$

#### Continuous Case (PDF)

Let $X$ be a continuous random variable, the _probability density function_
$f_X: \mathbb{R} \rightarrow [0, \infty]$ such that $f_X(x) =
\frac{dF_X(x)}{dx}$ (PDF) which satisfies:

$$f_X(x) \ge 0$$

$$\int_{-\infty}^{\infty} f(x) dx = 1$$

$$P_r(a\le X \le b) = \int_a^b f(x) dx$$

A continuous random variable can assume infinitely (uncountably) many
values, so it is reasonable that the probability of it assuming any specific
value chosen is zero:

$$P_r(X = x) = 0, \qquad \forall x\in \mathbb{R}$$

Consequently, including or excluding the endpoints of an interval does not
change its probability. Note that the density $f_X(x)$ is not the probability
$P_r(X=x)$: it describes how probability is distributed over the real line, and
probabilities are obtained by integration.

Random variables allow us use standard operations on functions to model the
randomness of a system. In practice we work directly with the distribution (pmf
or density) of a random variable.

### Notable Random Variables

Some random variables appear more than others, so a few of them are worthy of
their name. You will see those everywhere in nature, economics, populations, and
more.

- Bernoulli $X \sim Ber(p)$:

$$X(\omega)=\{0, 1\}$$

- Rademacher:

$$Y(\omega)=\{ -1, 1 \}$$

- Binomial $X\sim Bin(n, p)$:

$$P_x(J)=\{ \binom{n}{k}p^J(1-p)^{n-J},\ j=1...n\ |\ 0\ otherwise \}$$

- Poissont $X\sim Pois(\lambda)$:

$$P_x\{\frac{\lambda^xe^{-\lambda}}{x!}, n\in \mathbb{N}\cup \{ 0 \}\ |\ 0\ otherwise\}$$

- Geometric:

$$P(y)=\{ p(1-p)^{y-1},\ y\in \mathbb{N}\ |\ 0\ otherwise \}$$

- Uniform $X\sim Unif[a, b]$:

$$f_x(x)=\{ \frac{1}{b-a},\ x\in [a, b]\ |\ 0\ otherwise \}$$

- Normal (Gaussian) $X\sim N(\mu , \sigma^2)$:

$$f_x(x) = \frac{1}{\sqrt{2\pi \sigma^2}}e^{-\frac{1}{2}\frac{(x-\mu)^2}{\sigma^2}}$$

- Exponential $X\sim Exp(\lambda)$:

$$f_x(x)=\lambda e^{\lambda x}\mathbb{1}(x>0)$$

### Expected Value

#### Discrete case

Let $X$ be a discrete random variable taking values in $S$, with probability
mass function $p(\cdot)$. The _mean_ or _expected value_ is defined as:

$$\mu = \mathbb{E}[x] = \sum_{x\in S} x\cdot p_X(x)$$

#### Continuous case

If $X$ is a continuous random variable with density function $f_X(x) =
\frac{dF(x)}{dx}$, the expected value of $X$ is:

$$\mu = \mathbb{E}[X] = \int_{-\infty}^{\infty} x\cdot f_x(x) dx $$

The expectation only gives us an idea of the average value assumed by a random
variable, not of how much individual values may differ from this average.

#### Properties

The expected value is a linear function:

$$E[aX+b] = a\mathbb{E}[x]+b$$
$$E[g(x)]=\sum_{x\in R_x} g(x)p_x(x)$$

#### Notable formulas

- Bernoulli: $\mathbb{E}[x]=p$
- Binomial: $\mathbb{E}[x]=np$
- Geometric: $\mathbb{E}[x]= \frac{1}{p}-1$
- Normal: $\mathbb{E}[x]=\mu$
- Exponential: $\mathbb{E}[x]=\frac{1}{\lambda}$
- Poisson: $\mathbb{E}[x]=\lambda$

### Variance

Let $X$ be a random variable on a probability space. We define the _variance_
$\mathbb{V}ar[X]$ as:

$$\mathbb{V}ar[X]=\mathbb{E}[X^2]-\mathbb{E}[X]^2 = \mathbb{E}[(X-\mathbb{E}[X])^2]$$

This indicates the "spread" of values. Moreover:

$$\mathbb{V}ar[X]=\mathbb{E}(\mathbb{V}ar[X|Y]) + \mathbb{V}ar(\mathbb{E}[X|Y])$$


The _standard deviation_ is $\sigma = \sqrt{\mathbb{V}ar[X]}$, and has the same
units as $X$.

### Covariance

Let $X$ and $Y$ be two random variables on a probability space. We define the
covariance as:

$$\mathbb{C}ov[X, Y]=\mathbb{E}[(X-\mathbb{E}[X])(Y-\mathbb{E}[Y])]=\mathbb{E}[XY]-\mathbb{E}[X]\mathbb{E}[Y]$$

### Standardization

Given a random variable $X$, we can standardize it with this formula:

$$Z=g(Z)=\frac{X-\mathbb{E}[X]}{\sqrt{\mathbb{V}ar[X]}}$$

After this transformation:

- $\mathbb{E}[Z]=0$
- $\mathbb{V}ar[Z]=1$

The inverse operation can be computed too:

$$X=\sigma Z + \mu$$

### Markov Inequality

Let $Y$ be a random variable non negative, then $\forall a>0$:

$$P(Y\ge a)\le \frac{\mathbb{E}[y]}{a}$$

### Chebyshev Inequality

Let $Y$ be a random variable, $\mu = \mathbb{E}[y]$,
$\sigma^2=\mathbb{V}ar[y]$, then $\forall \epsilon > 0$:

$$P(|Y-\mu| \ge \epsilon)\le \frac{\sigma^2}{\epsilon^2}$$

## Probability distributions

### Bernoulli Distribution

Let us consider a random variable $X$ with image $im(X) = \{0, 1\}$ and $x \in
im(X)$. The probability that $X=1$ is denoted by a parameter $\mu \in [0,1]$, so
that $P_X(X=1|\mu ) = \mu$.

The PMF of the _Bernoulli distribution_ over $x$ can be written in the form:

$$Bern(x | \mu ) = \mu^x (1 - \mu)^{1-x}$$

If $X \sim Bern(\mu)$, then:

$$\mathbb{E}[X] = \mu$$

$$\mathbb{V}ar[X] = \mu (1-\mu)$$

#### Likelihood

Let $X_1, ..., X_N \sim^{i.i.d.} Bern(\mu)$ with unknown parameter $\mu \in [0,
1]$, and let $x_i \in \{0, 1\}$ denote the observed realization of $X_i$ for $i
= 0, .., N$. For the dataset $D=\{x_1, ..., x_N\}$, the joint PMF (viewed as a
likelihood function of $\mu$) is:

$$L(\mu) = p_X(x_1,...,x_N|\mu ) = \prod_{i=1}^N p(x_i | \mu) = \prod_{i=1}^N \mu^{x_i}(1-\mu)^{1-x_i} = \mu^{m} (1-\mu)^{N-m}$$

where $m = \sum_{i=1}^N \mathbb{I}(x_i = 1)$ is the number of observations $x_i$
equal to 1.

Given $D$, how can we estimate the parameter $\mu$?

To do this, we maximise the likelihood function $L(\mu)$, or, equivalently (!!),
its logarithm:

$$\ln p_X(D|\mu) = \sum_{i=1}^N \ln p_X(x_i|\mu )$$

$$\ln p_X(D|\mu) = (\ln \mu) \sum_{i=1}^N x_i + \ln (1-\mu )\sum_{i=1}^N (1-x_i)$$

We derive this and set it equal to 0, note that $\frac{d \ln(f(x))}{dx} =
\frac{\frac{d f(x)}{dx}}{f(x)}$. We obtain the _maximum likelihood estimator_:

$$\mu_{ML}=\frac{1}{N}\sum_{n=1}^N x_n$$

which is also known as the _sample mean_. If we denote the number of
observations of $x=1$ with $m$, since $x \in \{0, 1\}$, we can write this in the
form:

$$\mu = \frac{m}{N}$$

Note that this only works for a high value of $N$.

### Binomial distribution

Suppose $X_1, ..., X_N \sim^{i.i.d.} Bern(\mu)$ with $\mu \in [0, 1]$, and
define the random variable $M = \sum_{i=1}^N X_i$ (the number of observations
equal to 1 in a sample of size $N$), with realization $m \in \{0, 1, ... N\}$.
The PMF of $M$ follows the _binomial distribution_:

$$Bin(m|N, \mu) = \binom{N}{m} \mu^m(1-\mu)^{N-m} \qquad \binom{N}{m} \equiv
\frac{N!}{(N-m)!m!}$$

Using the binomial theorem:

$$(x+y)^n = \sum_{k=0}^n \binom{n}{k} x^{n-k} y^k = \sum_{k=0}^n \binom{n}{k}
x^k y^{n-k}$$

and by using $m! = m (m-1)!$ and $m^2 = m(m - 1) + m$, we obtain:

$$\mathbb{E}[M] = N \mu \qquad \mathbb{V}ar[M] = N \mu (1-\mu )$$

### Beta distributions

Now we develop a Bayesian treatment of parameter estimation for a Bernoulli
distribution (the same technique can be used for other distributions, such as
binomial and geometric), meaning that we introduce a prior distribution $p(\mu)$
over $\mu$.

Let the _gamma function_ $\Gamma$ be:

$$\Gamma (x) = \int_0^{\infty} u^{x-1}e^{-u}du$$

With the following properties:

- $\Gamma (1) = 1$

- $\Gamma (x+1) = x \Gamma (x)$

The gamma function generalizes the factorial function from the positive integers
to $\mathbb{C} \backslash \{0, -1, -2, ...\}$, it can be thought as the
continuous version of the factorial in the complex numbers.


Let $U$ be a continuous random variable taking values $\mu \in (0, 1)$, and let
$a, b >0$ be shape parameters. We say $U \sim Beta(a, b)$ if its PDF is given
by:

$$Beta(\mu | a, b) = \frac{\Gamma (a+b)}{\Gamma(a) \Gamma(b)}\mu^{a-1}(1-\mu)^{b-1} \qquad \mu \in (0, 1)$$

and 0 otherwise, satisfying the normalization condition:

$$\int_0^1 Beta(\mu | a, b) d\mu = 1$$

For $U \sim Beta(a, b)$, the expectation and variance are:

$$\mathbb{E}[U] = \frac{a}{a+b}$$

$$\mathbb{V}ar[U] = \frac{ab}{(a+b)^2 (a+b+1)}$$

The parameters $a > 0$ and $b > 0$ are often called _hyperparameters_ because
they control the distribution of the parameter $\mu$. In some sense, they
represent our assumptions or our prior knowledge.

We assume $U$ to be Beta-distributed, with given hyperparameters $a$ and $b$ and
$\mu \in im(U)$: $p(\mu) = Beta(\mu | a, b)$. Let $m$ and $l$ be the numbers of
positive and negative results, respectively $(N = m + l)$. Then:

$$p(\mu | m, l) \propto p(m, l | \mu ) p(\mu) \propto \mu^{m + a - 1} (1-\mu)^{l+b-1}$$

The posterior has the same form as the prior: it is again a Beta distribution
(key fact about the beta distribution):

$$p(\mu | m, l, a, b) = \frac{\Gamma (m+a+l+b)}{\Gamma (m+a) \Gamma (l+b)}\mu^{m+a-1} (1-\mu)^{l+b-1}$$

Our goal is to predict the outcome of the next trial, given the observed data
set $D$:

$$P(X_{N+1}=1 | D) = \int_0^1 P(X_{N+1}=1 | \mu) p(\mu | D) d\mu = \int_0^1 \mu p(\mu | D)
d\mu = \mathbb{E}[U | D]$$

$$P(X_{N+1}=1 | D) = \frac{m + a}{m + a + l + b}$$

When $m, l \rightarrow \infty,\ P(X_{N+1}=1 | D)$ reduces to the maximum likelihood
estimate $m/N$ (the sample mean)!

### Multinomial distribution

Binary variables describe quantities that can take one of two possible values.
Often, however, we encounter discrete variables that can take one of $K$
possible mutually exlusive states. A particularly convenient representation is
the _1-of-K_ scheme: the random vector $X = (X_1, ..., X_K)^T$ takes values $x =
(x_1, ..., x_K)^T \in \{0, 1\}^K$ in which exactly one component $x_k = 1$ and
all others equal  $0$, satisfying $\sum_{k=1}^K x_k = 1$. So, for instance, if
we have a variable that can take $K=6$ states and a particular observation of
the variable happens to correspond to the state where $x_3 = 1$, then $x$ will
be represented by:

$$x=(0, 0, 1, 0, 0, 0)^T$$

If we denote the probability that $x_k = 1$ by the parameter $\mu_k$ for $k = 1,
..., K$, then the PMF of $X$ is:

$$p_X(x|\mu) = \prod_{k=1}^K \mu_k^{x_k}$$

where $\mu = (\mu_1, ..., \mu_k)^T$ satisfied $\mu_k \ge 0$ for all $K$, and
$\sum_k \mu_{k=1}^K = 1$.

This is a generalization of the Bernoulli distribution to more than two
outcomes. Let $X = (X_1, ..., X_K)^T$ be the random vector taking values $x =
(x_1, ..., x_K)^T \in \{0, 1\}$ with $\sum_{k=1}^K x_k = 1$, then:

$$\mathbb{E}[X|\ \mu] = \sum_x p_X(x|\ \mu) x = (\mu_1, ..., \mu_k)^T = \mu$$

Let $D$ be a data set of $N$ independent observations $x_1, ..., x_n$. The
corresponding likelihood function takes the form:

$$p_X(D|\ \mu) = \prod_{i=1}^N \prod_{k=1}^K \mu_k^{x_{nk}} = \prod_{k=1}^K
\mu_k^{\sum_{i=1}^N x_{ik}} = \prod_{k=1}^K \mu_k^{m_k}$$

we see that the likelihood function depends on the $N$ data point only through
the $K$ quantities:

$$m_k = \sum_n x_{nk}$$

which represent the number of observations of $x_k = 1$. These are called the
_sufficient statistics_ for this distribution.

#### Log likelihood

To find the maximum likelihood solution for $\mu$, we maximize $\ln p_X(D|\mu)$
with respect to the components $\mu_k$ of $\mu$, subject to the constraint
$\sum_{k=1}^K \mu_k = 1$.

This can be achieved using a Lagrange multiplier $\lambda$, maximizing:

$$\sum_{k=1}^K m_k \ln \mu_k + \lambda (\sum_{k=1}^K \mu_k - 1)$$

Setting the derivative with respect to $\mu_k$ to zero, we obtain:

$$\mu_k = -m_k / \lambda$$

We can solve for the Lagrange multiplier $\lambda$ by substituting this into the
constraint $\sum_k \mu_k = 1$ to give $\lambda = - N$. Thus we obtain the
maximum likelihood solution in the form:

$$\mu_k^{ML} = \frac{m_k}{N}$$

which is the fraction of the $N$ observations for which $x_k = 1$.

We can consider the joint distribution of the quantities $m_1, ..., m_K$,
conditioned on the parameters $\mu$ and on the total number $N$ of observations.
So we have this PMF:

$$Mult(m_1, m_2, ..., m_K | \mu, N) = \binom{N}{m_1 m_2 ... m_k} \prod_{k=1}^K
\mu_k^{m_k}$$

which is known as the _multinomial_ distribution. The coefficient is called the
_multinomial coefficient_ which is the generalization of a binomial coefficient
from 2 outcomes up to $K$ outcomes: is the number of ways of partitioning $N$
objects into $K$ groups, each one of size $m_i$ and is given by:

$$\binom{N}{m_1 m_2 ... m_K} = \frac{N!}{m_1! m_2! ... m_K!}$$

Note that the variables $m_k$ are subject to the constraint:

$$\sum_{k=1}^K m_k = N$$

An example event that can be modeled in this way is the face of a dice.

### Dirichlet Distribution

We now introduce a family of prior distributions of the parameters $\{ \mu_k \}$
of the multinomial distribution. By inspection of the likelihood, the _conjugate
prior_ has the form:

$$p(\mu| \alpha) \propto \prod_{k=1}^K \mu_k^{\alpha_k - 1}$$

where $0 \le \mu_k \le 1$ and $\sum_k \mu_k = 1$. Here $\alpha_1, ..., \alpha_K$
are the parameters of the distribution, and $\alpha$ denotes $(\alpha_1, ...,
\alpha_K)^T$.

Because of the constraints, the distribution over the space of the $\{\mu_k\}$
is confined to a simplex of dimensionality $K-1$. The normalized form of the
distribution is:

$$Dir(\mu| \alpha) = \frac{\Gamma (\alpha_0)}{\Gamma (\alpha_1) \cdot \cdot
\cdot \Gamma (\alpha_K)} \prod_{k=1}^K \mu_k^{a_k - 1}$$

which is called the _Dirichlet_ distribution. Where $\alpha_0 = \sum_{k=1}^K
\alpha_k$

Multiplying the prior by the likelihood function, we obtain the posterior
distribution for the parameters $\{\mu_k \}$ in the form:

$$p(\mu| D, \alpha) \propto p(D|\mu) p(\mu | \alpha) \propto \prod_{k=1}^K
\mu_k^{a_k + m_k - 1}$$

The posterior preserved the form of a Dirichlet: the Diricklet is a conjugate
prior of the multinomial. This allows us to determine the normalization
coefficient so that:

$$p (\mu | D, \alpha) = Dir(\mu | \alpha + m) = \frac{\Gamma (\alpha_0 +
N)}{\Gamma (\alpha_1 + m_1) \cdot \cdot \cdot \Gamma(\alpha_K + m_K)} \prod_{k=1}^K \mu_k^{a_k + m_k - 1}$$

where we have denoted $m = (m_1, ..., m_K)^T$. As for the case of the binomial
distribution with its beta prior, we can interpret the parameters $\alpha_k$ of
the Dirichlet prior as an effective number of observations of $x_k = 1$.

The predictive probability of the next observation begin in state $k$ is:

$$p(x_k = 1 | D) = \frac{a_k + m_k}{a_0 + N}$$

When $K=2$, the Dirichlet distribution reduces to the Beta Distribution!

#### Key discovery

You can see that the Bernoulli likelihood is a special case of a Bernoulli for
$N$ events, with $N=1$. The Binomial likelihood is the N-Bernoulli but for any
order of events, and the Bernoulli likelihood is a special case of the Binomial
likelihood with $N=1, m=1$. The Binomial likelihood is a special case of the
Multinomial likelihood with $K=2$. Similarly, the Beta distribution is a special
case of the Dirichlet distribution with $K=2$. Fundamentally, the most general
formula is the Multinomial with Dirichlet prior; all the others are just special
cases.

### Gaussian Distribution

The Gaussian or _normal_ distribution is a popular PDF for continuous values. It
is defined with the following formula.

$$N(x| \mu, \sigma^2) = \frac{1}{\sqrt{2\pi \sigma^2}} exp(-\frac{(x-\mu)^2}{2\sigma^2})$$

Fully described by mean $\mu$ and variance $\sigma^2$

The _central limit theorem_ states that sums of many independent effects tend to
a Gaussian. For example, we assume Gaussian-distributed noise in linear
regression: $t = y(x, w) + \epsilon,\ \epsilon \sim N(0, \sigma^2)$.
Graphically, this looks like a bell curve, which is symmetric about $\mu$ and
its peak is $\frac{1}{\sqrt{2\pi}}$ at $x=0$.

#### Properties

We have a lot of interesting properties, they are not hard to prove. Let $X\sim
N(\mu, \sigma^2)$, consider the following properties:

- Normalisation: X is normalized; this property is derived from the Gaussian
  integral $\int_{-\infty}^\infty e^{-y^2/2}dy = \sqrt{2\pi}$

$$\int_{-\infty}^{\infty } N(x | \mu, \sigma^2 ) dx = 1$$

- Mean: with $y=x - \mu$, the term $y N(y | 0, \sigma^2 )$ is an odd function,
  so its integral is 0, and we can calculate the expected value:

  $$\mathbb{E}[X] = \int_{-\infty}^{\infty} (y + \mu ) N(y|0, \sigma^2 ) dy = 0
  + \mu = \mu$$

- Variance: $\mathbb{V}ar[X] = \mathbb{E}[(X - \mu)^2] = \sigma^2$, and the
  _precision_ is $\beta = 1 / \sigma^2$ (to derive this, use Feynman's trick:
  $\frac{d[\int_{-\infty}^{\infty} e^{-ay^2} dy]}{da} = \frac{d[\sqrt{\frac{\pi}{a}}]}{da}$)

- Mean = median = mode = $\mu$ by symmetry

- Linear transformations: if $X\sim N(\mu, \sigma^2)$ and $a\ne 0$, then:

$$aX + b \sim N(a\mu + b, a^2 \sigma^2)$$

- Standardisation: as a special case, the _standard normal_ distribution is:

$$Z = \frac{X - \mu}{\sigma} \sim N(0, 1)$$

- Sums: if $X_1 \sim N(\mu_1, \sigma_1^2)$ and $X_2 \sim N(\mu_2, \sigma_2^2)$
  are independent, then:

$$X_1 + X_2 \sim N(\mu_1 + \mu_2, \sigma^2_1 + \sigma_2^2)$$

- Averages: the mean of $N$ independent copies of $X$ satisfied $\bar{X} \sim
  N(\mu , \sigma^2 / N)$: averaging reduces the spread by a factor of $\sqrt{N}$

For a continuous variable, probabilities are _areas under the density_. With the
distribution function $F(x) = Pr(X\le x)$:

$$Pr(a\le X \le b) = \int_a^b N(x|\mu, \sigma^2) dx = F(b) - F(a)$$

#### The standard normal distribution function

$e^{-y^2}$ has no closed form so we cannot calculate it analytically; we use
table values instead. To do this practically, we only need the distribution
function of $Z\sim N(0, 1)$, computed once and for all:

$$\Phi = Pr(Z\le z) = \int_{-\infty}^z \frac{1}{\sqrt{2\pi}} e^{-t^2 / 2} dt$$

Since $X \le x$ if and only if $Z = \frac{X - \mu }{\sigma } \le \frac{x - \mu}{\sigma}$, for any $X \sim N(\mu, \sigma^2)$:

$$F(x) = \Phi (\frac{x- \mu}{\sigma}) \Rightarrow Pr(a \le X \le b) =
\Phi(\frac{b - \mu}{\sigma}) - \Phi (\frac{a - \mu}{\sigma})$$

There are some useful identities of $\Phi$:

- $\Phi (0) = 0.5$

- $\Phi (-z) = 1 - \Phi(z)$

- $P_r(X > x) = 1 - \Phi(z)$

- $P_r(|X - \mu| \le k \sigma) = 2\Phi (x) - 1$

The inverse $\Phi^{-1}$ gives _quantiles_: the value $x$ such that $P_r(X\le x) =
q$ is:

$$x = \mu + \sigma \Phi^{-1} (q)$$

You can remember quantiles with the $68-95-99.7$ rule:

- $P_r(|X - \mu| \le \sigma) \approx 0.683$

- $Pr(|X-\mu | \le 2 \sigma ) \approx 0.954$

- $Pr(|X-\mu | \le 3 \sigma ) \approx 0.997$

#### The Multivariate Gaussian Distribution

For a D-dimensional vector $x$, the multivariate Gaussian distribution takes the
form:

$$N(x|\mu, \Sigma) = \frac{1}{(2\pi)^{D/2}}
\frac{1}{|\Sigma|^{1/2}}exp(-\frac{1}{2}(x - \mu)^T \Sigma^{-1} (x - \mu))$$

where $\mu$ is the D-dimensional mean vector, $\Sigma$ is the $D \times D$
convariance matrix and $|\Sigma|$ is its determinant.

Let $\Delta$ be:

$$\Delta^2 = (x - \mu)^T \Sigma^{-1} (x - \mu)$$

The quantity $\Delta$ is called the _Mahalanobis distance_ form $\mu$ to $x$. It
reduces to the Euclidean distance when $\Sigma$ is the identity matrix.

Moments:

$$\mathbb{E}[X] = \mu \qquad \mathbb{V}ar[XX^T] = \mu \mu^T + \Sigma \qquad
\mathbb{C}ov[X] = \Sigma$$

#### The covariance Matrix

The covariance matrix $\Sigma$ is _symmetric_, since $\mathbb{C}ov[x_i, x_j] = \mathbb{C}ov[x_j,
x_i]$, and is assumed to be _positive definite_ (all eigenvalues are positive,
it is invertible and the determinant is greater than 0). The eigenvectors of
$\Sigma$ are real and can be chosen to form an _orthonormal_ set:

$$\Sigma u_i = \lambda_i u_i$$

$$u_i^T u_j = I_{ij} = 1\ if\ i=j,\ 0\ otherwise$$

Moreover:

$$\Sigma = \sum_{i=1}^D \lambda_i u_i u_i^T \qquad \Sigma^{-1} = \sum_{i=1}^D
\frac{1}{\lambda_i} u_i u_i^T$$

We have that:

$$\Delta^2 = \sum_{i=1}^D \frac{y_i^2}{\lambda_i}$$

where $y_u = u_i^T (x - \mu )$. We can interpret $y = (y_1, ..., y_d)^T$ as a
new coordinate system:

$$y = U (x - \mu)$$

where $U$ is the orthogonal matrix whose rows are the $u_i^T$, so that $UU^T =
U^T U = I$, meaning that it only rotates the space.

The idea of this is to center each vectors by shifting it by $\mu$, then we
rotate them with $U$ to get the new coordinate system by projecting each vector
to its eigenvalue without scaling! Therefore, $y$ is the coordinate vector of
$(x - \mu)$ expressed in the orthonormal eigenvector basis of $\Sigma$.

#### Conditional Gaussian Distributions

Suppose $x$ is a D-dimensional vector with Gaussian distribution $N(x|\mu,
\Sigma)$, and that we partition $x$ into two disjoint subsets $x_a$ and $x_b$:

$$
\bm{x} = \begin{pmatrix} \bm{x}_a \\ \bm{x}_b \end{pmatrix} 
\qquad\qquad 
\bm{\mu} = \begin{pmatrix} \bm{\mu}_a \\ \bm{\mu}_b \end{pmatrix} 
\qquad\qquad 
\bm{\Sigma} = \begin{pmatrix} \bm{\Sigma}_{aa} & \bm{\Sigma}_{ab} \\ \bm{\Sigma}_{ba} & \bm{\Sigma}_{bb} \end{pmatrix}
$$

It is convenient to work with the _precision matrix_ $\Lambda = \Sigma^{-1}$:

$$
\bm{\Lambda} = \begin{pmatrix} \bm{\Lambda}_{aa} & \bm{\Lambda}_{ab} \\ \bm{\Lambda}_{ba} & \bm{\Lambda}_{bb} \end{pmatrix}
$$

Our goal is to find the distribution of $x_a$ given $x_b,\ p(x_a | x_b)$. This
can be obtained by fixing $x_b$ in $p(x)$ and renormalising. The result is again
a Gaussian:

$$p(x_a | x_b) = N(x_a | \mu_{a|b}, \Sigma_{a|b})$$

where:

$$\mu_{a|b} = \mu_a + \Sigma_{ab} \Sigma_{bb}^{-1} (x_b - \mu_b)$$

$$\Sigma_{a|b} = \Lambda_{aa}^{-1} = \Sigma_{aa} - \Sigma_{ab} \Sigma_{bb}^{-1}
\Sigma_{ba}$$

The _marginal_ distribution is Gaussian too:

$$p(x_a) = \int p(x_a, x_b) dx_b = N(x_a | \mu_a, \Sigma_{aa})$$

#### Bayes theorem for Gaussian Variables

Given a Gaussian distribution for $x$ and a conditional Gaussian distribution
for $y$ given $x$, of the form

$$p(x) = N(x|\mu, \Lambda^{-1}) \qquad \qquad p(y|x) = N(y | Ax + b, L^{-1})$$

where $\mu, A$ and $b$ are parameters governing the means, and $\Lambda$ and $L$
are precision matrices. The marginal distribution of $y$ and the conditional
distribution of $x$ given $y$ are:

$$p(x) = N(y | A\mu + b, L^{-1} + A \Lambda^{-1} A^T)$$

$$p(x | y) = N(x | \Sigma\{A^T L(y = b) + \Lambda \mu \}, \Sigma )$$

where $\Sigma = (\Lambda + A^T L A)^{-1}$

### Learning the Parameters of a Gaussian

#### Log likelihood

Given i.i.d observations $X = (x_1, ..., x_N)^T, x_i\in \mathbb{R}^D$, the log
likelihood function of a Normal distribution is:

$$L(\mu, \Sigma) = \ln p(X|\mu, \Sigma) = \ln \prod_{i=1}^N \frac{1}{(2\pi)^{D/2}}\frac{1}{|\Sigma|^{1/2}} e^{-\frac{1}{2} (x_i - \mu)^T\Sigma^{-1}(x_i - \mu)} = $$

$$= \ln p(X| \mu, \Sigma) = - \frac{ND}{2} \ln (2\pi) - \frac{N}{2} \ln |\Sigma| -
\frac{1}{2} \sum_{i=1}^N (x_i - \mu)^T \Sigma^{-1} (x_i - \mu)$$


Knowing that $(x-\mu)^T = x^T - \mu^T$, and the following sufficient statistics:

$$\sum_i x_i \qquad \sum_i x_i x_i^T$$

we can calculate the gradient and set it to 0 to find the maximum likelihood
parameters:

$$\frac{\partial L(\mu, \Sigma)}{\partial \mu} = 0 \qquad \frac{\partial L(\mu,
\Sigma)}{\partial \Sigma} = 0$$

$$\mu_{ML} = \frac{1}{N} \sum_i x_i \qquad \Sigma_{ML} = \frac{1}{N} \sum_i (x_i - \mu_{ML})(x_i - \mu_{ML})^T$$

If we are estimating $\mu_{ML} = \frac{1}{N}\sum_{i=1}^N x_i$, then
$\Sigma_{ML}$ is biased: $\mathbb{E}[\Sigma_{ML}] = \frac{N-1}{N}\Sigma$.
Dividing by $N-1$ instead of $N$ removes the bias.

#### Sequential Estimation

We can update the mean as new experiments are gathered (sequential estimation):

$$\mu_{ML}^{(N)} = \frac{1}{N} \sum_{i=1}^N x_i = \frac{1}{N} x_N + \frac{1}{N} \sum_{i=1}^{N-1} x_i = \frac{1}{N} x_N + \frac{N-1}{N} \mu_{ML}^{N-1}$$

$$  = \mu_{ML}^{(N-1)} + \frac{1}{N} (x_N - \mu_{ML}^{(N-1)}) $$

#### Robbins-Monro algorithm

We can generalize the previous approach. Consider a pair of random variables
$\theta$ and $z$ governed by a joint distribution $p(z, \theta)$. By definition,
the maximum likelihood solution $\theta_{ML}$ is a stationary point of the log
likelihood function of the probability of a set of $N$ points $D = (x_1, x_2,
..., x_N)$:

$$\nabla_{\theta} \ln p(D | \theta) = 0$$

$$\frac{\partial }{\partial \theta}\{ \frac{1}{N} \sum_{i=1}^N \ln p(x_i |
\theta) \} = 0$$

Exchanging derivative and summation, and taking the limit $N \rightarrow \infty$
(using the Law of Large Numbers):

$$\lim_{N \rightarrow \infty} \frac{1}{N} \sum_{i=1}^N \frac{\partial}{\partial
\theta} \ln p(x_i | \theta ) = \mathbb{E}_x[\frac{\partial}{\partial \theta} \ln
p(x|\theta )]$$

For a general random variable $z$, we define a deterministic function
$f(\theta)$, called the _regression function_:

$$f(\theta) = \mathbb{E}[z|\theta ] = \int_{-\infty}^{\infty} zp(z|\theta ) dz$$

Let $z = -\frac{\partial}{\partial \theta} \ln p(x | \theta)$ (the negative
score function). Finding the maximum likelihood solution is finding the root of
a regression function (specifically, a stationary point of the expected
log-likelihood, when $z$ is chosen to be the negative score function)! So our
goal is to find a root $\theta^*$ such that $f(\theta^*) = 0$.

Assume that the conditional variance of $z$ is finite:

$$\mathbb{E} [(z - f)^2 | \theta ] < \infty $$

and, without loss of generality, that $f(\theta)$ is monotone across the root
(speficailly, $f(\theta) < 0$ if $\theta < \theta^*$ and $f(\theta) > 0$ if
$\theta > \theta^*$). Then the Robbins-Monro algorithm defines a sequence of
successive estimates of $\theta^*$. At each step $N$, we do not update $z$
recursively from $z_{N-1}$; rather, we observe a new noisy sample $z_N$ (using
the current estimate $\theta^{(N-1)}$) and newly observed data $x_N$) and use it
to update $\theta$:

$$\theta^{(N)} = \theta^{(N-1)} - a_{N-1} z(\theta^{(N-1)})$$

Substituting $z(\theta^{(N-1)}) = -\frac{\partial}{\partial \theta^{(N-1)}}\ln
p(x_N | \theta^{(N-1)})$ gives sequential gradient ascent on the log-likelihood:

$$\theta^{(N)} = \theta^{(N-1)} + a_{N-1} \frac{\partial}{\partial \theta^{(N-1)}} \ln p(x_N | \theta^{(N-1)})$$

where $z(\theta^{(N-1)})$ is an observed value of $z$ when $\theta$ takes the
value $\theta^{(N-1)}$, and the coefficients $\{a_N\}$ satisfy:

- $\lim_{N \rightarrow \infty} a_N = 0$

- $\sum_{N=1}^{\infty} a_N = \infty$

- $\sum_{N=1}^{\infty} a_N^2 < \infty$

Under these conditions the sequence converges to the root $\theta^*$ with
probability one.

Example (Gaussian Mean): For the mean of a Gaussian distribution with known
variance $\sigma^2$, $\theta^{(N)}$ is $\mu_{ML}^{(N)}$, and the random variable
$z$ is given by:

$$z = - \frac{\partial}{\partial \mu_{ML}} \ln p(x | \mu_{ML}, \sigma^2) =
-\frac{1}{\sigma^2} (x - \mu_{ML})$$

Choosing the coefficients $a_{N-1} = \sigma^2 / N$ we obtain

$$\mu_{ML}^{(N)} = \mu_{ML}^{(N-1)} + \frac{1}{N} (x_N - \mu_{ML}^{(N-1)})$$

which is exactly the sequential formula derived before.

#### General likelihood estimation algorithm

A general recipe for maximum likelihood with a model $p(x|\theta )$:

1. Write the _negative log-likelihood_ $NLL(\theta) = -\sum_{i=1}^N \ln p(x_i|
   \theta )$

2. If $\nabla NLL(\theta ) = 0$ can be solved, use the _closed form_:

   - Bernoulli: $\mu_{ML} = m/N$
   - Multinomial: $\mu_{k, ML} = m_K/N$
   - Gaussian: $\mu_{ML} = \bar{x},\ \sigma_{ML}^2 = \frac{1}{N} \sum_i (x_i -
     \bar{x})^2$

3. Otherwise, minimise $NLL$ _numerically_, with various methods (gradient
   descent, Newton, BGFS). For instance, the shape parameter of the Gamma
   distribution has no closed form.

#### Example: unknown mean

Assume $\sigma^2$ is known, we consider the task of inferring the mean $\mu$
given a set of $N$ i.i.d. observations $x = \{ x_1, ..., x_N \}$. The likelihood
function is:

$$p(x|\mu ) = \prod_{i=1}^N p(x_1 | \mu ) = \frac{1}{(2\pi \sigma^2)^{N/2}}
exp(-\frac{1}{2\sigma^2} \sum_{i=1}^N (x_i - \mu )^2)$$

This is a Gaussian shape as a function of $\mu$ (but not a distribution over
$\mu$). The conjugate prior is therefore a Gaussian over $\mu$:

$$p(\mu ) = N(\mu | \mu_0, \sigma_0^2)$$

which gives the posterior $p(\mu | x ) \propto x(x | \mu ) p(x)$.

By completing the square in the exponent, and with $\mu =
\frac{1}{N}\sum_{i=0}^N x_i$ we obtain:

$$p(\mu | x) = N(\mu | \mu_N, \sigma^2_N)$$

where:

$$\mu_N = \frac{\sigma^2}{N \sigma^2_0 + \sigma^2} \mu_0 + \frac{N \sigma_0^2}{N\sigma^2 + \sigma^2} \mu_{ML} \qquad \mu_{ML} = \frac{1}{N}\sum_{i=1}^{N}x_i \qquad \frac{1}{\sigma_N^2} = \frac{1}{\sigma_N^2} + \frac{N}{\sigma^2}$$

So the posterior mean is a compromise between the prior mean $\mu_0$ and the
maximum likelihood solution $\mu_{ML}$. We also see that each observation
increases the precision of the posterior by $1/\sigma^2$.

The posterior after $N-1$ observations become the prior when we observe the
$N$-th value:

$$p(\mu | x) \propto p(\mu)p(x | \mu ) = [p(\mu)\prod_{i=1}^{N-1}p(x_i | \mu)]
p(x_N | \mu)$$

$$\propto N(\mu | \mu_{N-1}, \sigma_{N-1}^2)p(x_N|\mu )$$

#### Example: Unknown precision

Let us now assume that $\mu$ is known, and infer the _precision_ $\lambda =
\frac{1}{\sigma^2}$. The likelihood function for $\lambda$ is:

$$p(x | \lambda ) = \prod_{i=1}^N N(x_i | \mu, \lambda^{-1}) \propto^{N/2} exp(-\frac{\lambda }{ 2} \sum_{i=1}^N (x_i - \mu)^2)$$

As a function of $\lambda$ this has the shape of a _gamma distribution_:

$$Gam(\lambda | a, b) = \frac{1}{\Gamma (a)} b^a \lambda^{a-1} e^{-b\lambda}
\qquad \mathbb{E}[ \lambda ] = \frac{a}{b} \qquad \mathbb{V}ar[\lambda] =
\frac{a}{b^2}$$

Combining a gamma prior $Gam(\lambda | a_0, b_0)$ with the likelihood function
for $\lambda$ we obtain:

$$p(\gamma | x) \propto \lambda^{a_0 - 1} \lambda^{N/2} exp (-b_0 \lambda -
\frac{\lambda}{2} \sum_{i=1}^N (x_i - \mu)^2)$$

This is again a gamma distribution, $Gam(\lambda | a_N, b_N)$ with:

$$a_N = a_0 + N / 2 \qquad b_N = b_0 + \frac{1}{2} \sum_{i=1}^N (x_i - \mu)^2 =
b_0 + \frac{N}{2} \sigma_{ML}^2$$

#### Exercise: Unknown Mean and Precision

If both $\mu$ and $\lambda$ are unknown, the joint likelihood function is:

$$p(x | \mu, \lambda ) = \prod_{i=1}^N
(\frac{\lambda}{2\pi})^{1/2}exp(-\frac{\lambda}{2}(x_i - \mu)^2)$$

$$\propto [\lambda^{1/2}exp(-\frac{\lambda \mu^2}{2})]^N exp(\lambda \mu
\sum_{i=1}^N x_i - \frac{\lambda}{2}\sum_{i=1}^N x_i^2)$$

We need a prior with the same functional dependence on $\mu$ and $\lambda$. The
_Gaussian-gamma_ (or normal-gamma) distribution:

$$p(\mu, \lambda) = N(\mu | \mu_0, (\beta \lambda)^{-1})Gam(\lambda | a, b)$$

#### Multivariate Conjugate Priors

For a D-dimensional Gaussian $N(x | \mu, \Lambda^{-1})$:

- $\mu$ unknown, $\Lambda$ is known: the conjugate prior $p(\mu)$ is a Gaussian

- $\Lambda$ is unknown, $\mu$ is known: the conjugate prior $p(\Lambda)$ is a
  Wishart distribution

  $$W(\Lambda | W, \nu) = B | \Lambda |^{(\nu - D - 1) / 2} exp(-\frac{1}{2}Tr(W^{-1}\Lambda))$$

  where $\nu$ is the number of degree of freedom, $W$ is a $D \times D$ scale
  matrix and $B$ a normalisation constant.

- $\mu$ and $\Lambda$ both unknown: the conjugate prior is the Gaussian-Wishart
  distribution:

  $$p(\mu, \Lambda | \mu_0, \beta, W, \nu) = N(\mu | \mu_0, (\beta \Lambda)^{-1}) W(\Lambda | W, \nu)$$

### Student's t-Distribution

If we have a univariate Gaussian $N(x | \mu, \tau^{-1})$ together with a gamma
prior $Gam(\tau | a, b)$ over its precision, and we integrate out the precision,
we obtain the marginal distribution of $x$:

$$p(x | \mu, a, b) = \int_{0}^{\infty } N(x | \mu, \tau^{-1}) Gam(\tau | a, b)
d\tau = $$

$$= \frac{\Gamma(\frac{\nu + 1}{2})}{\sqrt{\pi \nu} \Gamma (\frac{\nu}{2})}
\sqrt{\lambda}[ 1 + \frac{\lambda (x - \mu)^2}{\nu} ]^{-\frac{\nu + 1}{2}} =
St(x | \mu, \lambda, \nu)$$

where $\nu = 2a$ (the _degrees of freedom_) and $\lambda = a / b$ (the precision
of the t-distribution). This is essentially an infinite mixture of Gaussians
with the same mean and different precisions. For $\nu = 1$ it is the _Cauchy_
distribution; for $\nu \rightarrow \infty$ it becomes $N(x | \mu, \lambda^{-1})$

Informally, with the t-Distribution we handle better the outliers: they do not
affect dramatically the variance. For a small sample size, the tails are heavier
meaning that there is more uncertainty: estimation introduces uncertainty (!!!).
As the sample size increases, the t-Distribution converges to a Normal
distribution.

If you know the standard deviation, use the Gaussian. If you are estimating the
standard deviation, use the Student's T distribution, unless your sample size if
more than 30.

#### Estimating the paramiters of a t-Distribution

We are now interested in estimating the parameters of a t-Distribution. There is
_no closed form_. Setting the derivatives of the log-likelihood to zero gives:

$$\mu = \frac{\sum_i w_i x_i}{\sum_i w_i}$$

$$\lambda^{-1} = \frac{1}{N} \sum_i w_i (x_i - \mu )^2$$

with: $w_i = \frac{\nu + 1}{\nu + \lambda (x_i - \mu )^2}$. But the weights
$w_i$ depend on $\mu$ and $\lambda$ themselves.

Iteratively reweithted estimation, for fixed $\nu$:

1. Start from $\mu = median(x)$ and $\lambda^{-1} =$ sample variance

2. Compute the weights $w_i$, then update $\mu$ (weighted mean) and
   $\lambda^{-1}$; repeat until convergence

The D-dimensional case is:

$$St(x | \mu, \Lambda , \nu) = \frac{\Gamma(D/2 + \nu / 2)}{\Gamma(\nu / 2)}
\frac{|\Lambda |^{1/2}}{(\pi \nu)^{D/2}} [1 + \frac{\Delta^2}{\nu}]^{-D/2 - \nu
/2}$$

where $\Delta^2 = (x - \mu)^T \Lambda (x-\mu)$ is the squared Mahalanobis
distance.

Properties:

- $\mathbb{E}[x] = \mu$, if $\nu > 1$

- $\mathbb{C}ov[c] = \frac{\nu}{\nu - 2} \Lambda^{-1}$, if $\nu > 2$

- $mode[x] = \mu$

### Beyond the Gaussian

#### Periodic variables

Sometimes we need to model data with a periodic behaviour, such as when days and
hours are variables in the problem. Such quantities are naturally represented by
_angular_ (polar) coordinates $0 \le \theta < 2\pi$. Consider the problem of
evaluating the mean of a set of observations $D = \{\theta_1, ..., \theta_N\}$
(measured in radians). The simple average $\frac{1}{N}\sum_{i=1}^N \theta_i$ is
strongly coordinate dependent so it does not work.

Each $\theta_i$ can be represented as a point on the unit circle, i.e. a
two-dimensional unit vector:

$$x_i = (\cos \theta_i, \sin \theta_i )$$

and we can compute the mean as $\bar{x} = \frac{1}{N} \sum_{i=1}^N x_i$.

Writing $\bar{x} = (\bar{r} \cos \bar{\theta}, \bar{r} \sin \bar{\theta})$ we
have:

$$\bar{r} \cos \bar{\theta} = \frac{1}{N} \sum_{i=1}^N \cos \theta_i \qquad
\bar{r} \sin \bar{\theta} = \frac{1}{N} \sum_{i=1}^N \sin \theta_i$$

Since $\tan \theta = \frac{\sin \theta}{\cos \theta}$, we obtain:

$$\bar{\theta} = tan^{-1} \{ \frac{\sum_{i=1}^N \sin \theta_i}{\sum_{i=1}^N \cos
\theta_i} \}$$

which does not depend on the choice of origin.

#### Von Mises Distribution

The _von Mises distribution_ is the periodic generalisation of the Gaussian
distribution. By convention, we consider distributions $p(\theta)$ with period
$2\pi$:

$$\forall \theta: p(\theta) \ge 0, \qquad \int_0^{2\pi} p(\theta) d\theta = 1
\qquad \forall \theta: p(\theta) = p(\theta + 2\pi)$$

Consider a Gaussian distribution over two variables $x = (x_1, x_2)$ with mean
$\mu = (\mu_1, \mu_2)$ and covariance matrix $\Sigma = \sigma^2 I$:

$$p(x_1, x_2) = \frac{1}{2\pi \sigma^2} exp(-\frac{(x_1 - \mu_1)^2 + (x_2 -
\mu_2)^2}{2 \sigma^2})$$

Transform from Cartesian coordinates $(x_1, x_2)$ to polar coordinates $(r,
\theta )$, and similarly for the mean:

$$x_1 = r \cos \theta,\qquad x_2 = r \sin \theta \qquad \mu_1 = t_0 \cos
\theta_0 \qquad \mu_2 = r_0 \sin \theta_0$$

Conditioning on the unit circle $(r=1)$, the exponent of the Gaussian becomes:

$$-\frac{1}{2\sigma^2} \{ (\cos \theta - r_0 \cos \theta_0)^2 + (\sin \theta -
r_0 \sin \theta_0)^2 \}$$
$$ = -\frac{1}{2\sigma^2} \{1 + r_0^2 - 2r_0 \cos \theta
\cos \theta_0 - 2 r_0 \sin \theta \sin \theta_0\}$$
$$ = \frac{r_0}{\sigma_2} \cos(\theta - \theta_0) + const$$

Defining $m = r_0 / \sigma^2$, the _von Mises distribution_, or _circular
normal_, is:

$$p(\theta | \theta_0, m) = \frac{1}{2 \pi I_0 (m)} exp(m \cos (\theta -
\theta_0))$$

where:

- $\theta_0$ is the mean of the distribution

- $m$ is the _concentration parameter_ (the analogue of the inverse variance of a
  Gaussian)

- $I_0(m)$ is the zeroth-order modified Bessel function of the first kind

$$I_0(m) = \frac{1}{2\pi} \int_0^{2\pi} exp(m \cos \theta) d\theta$$

The log likelihood function is:

$$\ln p(D | \theta_0, m) = -N \ln (2\pi) - N \ln I_0(m) + m\sum_{i=1}^N \cos
(\theta_i - \theta_0)$$

Setting the derivative with respect to $\theta_0$ equal to zero gives:

$$\sum_{i=1}^N \sin (\theta_i - \theta_0) = 0$$

Using $sin(\alpha - \beta) = \sin \alpha \cos \beta \sin \beta$:

$$\sum_{i=1}^N \sin(\theta_i - \theta_0) = 0$$

$$\Rightarrow \sum_{i=1}^N (\cos \theta_0 \sin \theta_i - \cos \theta_i \sin
\theta_0) = 0$$

$$\Rightarrow \cos \theta_0 (\sum_{i=1}^N \sin \theta_i) = \sin \theta_0
(\sum_{i=1}^N \cos \theta_i)$$

$$\Rightarrow \theta_0^{ML} = \tan^{-1} \{ \frac{\sum_i \sin \theta_i}{\sum_i \cos
\theta_i} \}$$

Which is the same result as the mean of the observations viewed as unit vectors.

Maximising with respect to $m$, and using $I_0'(m) = I_1(m)$, we obtain:

$$A(m_{ML}) = \frac{1}{N} \sum_{i=1}^N \cos (\theta_i - \theta_0^{ML})$$

where $A(m) = \frac{I_1 (m)}{I_0 (m)}$. The right-hand side can be written as:

$$A(m_{ML}) = (\frac{1}{N}\sum_{i=1}^N \cos \theta_i) \cos \theta_0^{ML} +
(\frac{1}{N} \sum_{i=1}^N \sin \theta_i) \sin \theta_0^{ML}$$

The function $A(m)$ can be inverted numerically to obtain $m_{ML}$.

#### Mixtures of Gaussians

A single Gaussian cannot capture _moltimodal_ data. A linear superposition of
$K$ Gaussians can:

$$p(x) = \sum_{k=1}^K \pi_k N(x | \mu_k, \Sigma_k)$$

where the _mixing coefficients_ satisfy $0 \le \pi_k \le 1$ and $\sum_k \pi_k =
1$.

We do not have a closed form, but we can use some iterative algorithms (_EM
algorithm_). For example, if we have 1000 response times of a web service behind
a cache, were most requests are hits (fast) and the others are misses (slow), we
can model this with a mixture of gaussians.

A problem that arises is to decide which gaussian component produced a certain
event. To work this out, think of a hidden choice $k$ with prior $p(k) = \pi_k$.
By bayes' theorem, the posterior of compenet $k$ given $x$ is its
responsibility:

$$\gamma_k (x) = p(k | x) = \frac{\pi_k N(x | \mu_k, \sigma^2_k)}{\sum_{j=1}^K
\pi_j N(x | \mu_j, sigma^2_j)}$$

The log-likelihood is:

$$\ln p(x | \pi, \mu, \sigma) = \sum_{n=1}^N \ln \sum_{k=1}^K \pi_K N(x_n |
\mu_k, \sigma^2_k)$$

but this has no closed form. But if we knew the responsibilities $\gamma_{nk} =
\gamma_k (x_n)$, each component would be a weighted Gaussian NL problem. The
Expectation-Maximization (EM) algorithm would look like this:

1. E-step: compute $\gamma_{nk}$ with the current parameteres

2. M-step: with $N_k = \sum_n \gamma_{nk}$ (the effective number of points of
   component $k$)

$$\pi_k = \frac{N_k}{N} \qquad \mu_k = \frac{1}{N_k} \sum_n \gamma_{nk} x_n
\qquad \sigma^2_k = \frac{1}{N_k} \sum_n \gamma_{nk} (x_n - \mu_k)^2$$

3. Repeat until the log-likelihood stops increasing (as for the t-distribution
   weight)

The maximum likelihood always grows with $K$ (a mixture with $K$ components can
mimic one with $K-1$). For this reason, we need to penalise the number of
parameters $P(3K - 1\ in\ 1D)$ such that the lowest value wins.

$$BIC = -2\ln p(x | \theta_{ML}) + P \ln N$$


## Bayesian curve fitting

The goal in the curve fitting problem is to be able to make predictions for the
target variable $t$ given some new value of the input variable $x$ on the basis
of a set of training data comprising $N$ input values $X = (x_1, ..., x_N)^T$
and their corresponding target values $T = (t_1, ..., t_N)$ (the dataset $D$).

Suppose we model a curve using a linear combination of basis functions $\phi (x)
= (\phi_0(x), \phi_1(x), ..., \phi_{M-1}(x))^T$ where $\phi_i(x) = x^i$:

$$y(x, W) = W^T\phi(x)$$

We can express our uncertainty over the value of the target variable using a
probability distribution; for this purpose, we shall assume that, given the
value of $x$, the corresponding value of $t$ has a Gaussian distribution with a
mean equal to the value $y(x, W)$ of the polynomial curve. Thus we have:

$$p(t | x, W, \beta) = N(t | y(x, W), \beta^{-1})$$

$$p(T | X, W, \beta) = \prod_{n=1}^N N(t_n | y(x_n, W), \beta^{-1})$$

where we have defined a precision parameter $\beta$ corresponding to the inverse
variance of the distribution.

To estimate $W^*$, the frequentist approach would be to maximise the log
likelihood by calculating the gradient of $y(x, W)$ and setting it to 0.

$$\ln p(T | X, W, \beta) = -\frac{\beta}{2} \sum_{n=1}^N \{ y(x_n, W) -t_n \}^2
+ \frac{N}{2}\ln \beta - \frac{N}{2} \ln (2\pi)$$

Instead, let us consider a Bayesian approach and introduce a prior distribution
$p(w)$ on the parameter $w$

$$|\Sigma| = |\alpha^{-1} I| = (\alpha)^{-D} \qquad D = M+1$$

$$p(W | \alpha) = N(W | 0, \alpha^{-1} I) =
(\frac{\alpha}{2\pi})^{(M+1)/2}e^{-\frac{\alpha}{2}W^TW}$$

where $\alpha$ is the precision of the distribution, and $M+1$ is the total
number of elements in the vector $w$ for a $M^{th}$ order polynomial ($D=M+1$
because of the bias $w_0$).

Using Bayes' theorem, the posterior distribution for $W$ is proportional to the
product of the prior distribution and the likelihood function:

$$p(W | X, T, \alpha, \beta) \propto p(T | X, W, \beta) p(W | \alpha)$$

$$p(W | X, T, \alpha, \beta) \propto \prod_{i=0}^N N(y(x_i, W), \beta^{-1}) N(0,
\alpha^{-1} I)$$

We can now determine $W$ by finding the most probable value of $W$ given the
data, in other words by maximizing the posterior distribution. This technique is
called _maximum posterior_, or simply $MAP$. Taking the negative logarithm of
the posterior and combining it with the prior and the log likelihood we find
that the maximum of the posterior is given by the minimum of:

$$\frac{\beta}{2}\sum_{n=1}^N\{ y(x_n, W) - t_n \}^2 + \frac{\alpha}{2}W^T W$$

We can interpret the term on the right as a regularizing factor of the form
$\lambda ||W||^2$ with $\lambda = \frac{\alpha}{\beta}$ which is used to
discourage big values of $w_i$.

Although we have included a prior distribution $p(W | \alpha)$, we still need to
make a point estimate of $W$ for a full Bayesian treatment. This consists of a
consistent application of the sum and product rules of probability, which allow
the predictive distribution to be written in the form (using both rules):

$$p(t | x, X, T) = \int p(t | x, W) p(W | X, T) dw$$

#### Proof

$$p(t) =^{sum} \int p(t, W) dw =^{product} \int p(t | W) p(W) dw \quad
\square$$

Where we assume Gaussian noise and a Gaussian prior over weights as seen before:

$$p(t | x, W, \beta) = N(t | y(x, W), \beta^{-1}),\qquad p(W|\alpha ) = N(W | 0,
\alpha^{-1} I)$$

Because both are Gaussian, the posterior $p(w | X, T)$ is also Gaussian, and can
be computed in closed form using Bayes' theorem for Gaussian variables. We apply
the sum and product rules of probability to find the predictive distribution:

$$p(t | x, X, T) = \int p(t | x, W) p(W | X, T) dw = N(t | m(x), s^2(x))$$

where the predictive mean and variance are given by

$$m(x) = \beta \phi(x)^T S \sum_{n=1}^N \phi(x_n)t_n$$

$$s^2(x) = \beta^{-1} + \phi(x)^T S \phi(x)$$

Where $\phi(x)$ is a vector with elements $\phi_i(x) = x^i$ for $i = 0, ..., M$,
and the matrix $S$ is given by:

$$S^{-1} = \alpha I + \beta \sum_{n=1}^N \phi(x_n)\phi(x)^T$$

We are now interested in computing the posterior and the predictive
distribution. With the polynomial features $\phi (x) = (1, x, ..., x^M)^T$ and
the design matrix $\Phi$ whose rows are $\phi (x_n)^T$, Bayes' theorem for
Gaussian variables gives:

$$p(w | X, T) = N(w | m_N, S_N) \qquad S_N^{-1} = \alpha I + \beta \Phi^T \Phi
\qquad m_N = \beta S_N \Phi^T t$$

where $m_N = (\frac{\alpha}{\beta} I + \Phi^T \Phi)^{-1} \Phi^T t$ is the _ridge
regression_ solution with $\lambda = \alpha / \beta$, meaning that the prior
acts as a regulariser.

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

TODO: arrive at the following formula with bishop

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

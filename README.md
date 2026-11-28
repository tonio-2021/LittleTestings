# Little Testings

This is a collection of small things I try while going through different
topics from university. Most of them are just short experiments to make the
ideas a bit more concrete.

## Folders

- `learning` has the small JAX examples.
- `monte_carlo` has the random sampling and integration experiments.
- `optimization` has gradient descent and other small optimization examples.
- `graph_algorithms` has the vertex-cover and independent-set examples.

The tests stay beside the code they check. To run all of them from the main
folder:

```bash
python3 -m unittest discover
```

## Estimating pi, logarithms, and e with random points

This started as a small Monte Carlo experiment for approximating pi. I added
two related experiments to see what else the same random-area idea can do.

The idea is simple: scatter 10,000 random points across the square
`[-1, 1] × [-1, 1]` and count how many fall inside the unit circle. The
circle covers `pi / 4` of the square, so multiplying that fraction by four
gives us an estimate of pi.

For a logarithm, the notebook counts points below `1/x`, since the area from
1 to a value is its natural logarithm. It then estimates Euler's number by
looking for the point where that accumulated area reaches 1.

## Try it yourself

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook monte_carlo/monte_carlo_pi.ipynb
```

The notebook uses the fixed seed `42`, so you should get the same result each
time you run it.

## Vertex cover from a maximal matching

This is a small implementation of the 2-approximation for vertex cover that
uses a maximal matching. It takes any remaining edge, adds both endpoints to
the cover, and then removes the edges that are already covered.

It does not always find the smallest possible cover, but it is quite simple
and the result is never more than twice as large as an optimal cover.

Run the example with:

```bash
python3 -m graph_algorithms.maximal_matching_vertex_cover
```

The tests only use Python's standard library:

```bash
python3 -m unittest graph_algorithms.test_maximal_matching_vertex_cover
```

## Exact vertex cover on a tree

The approximation above works for general graphs, but on a tree it is possible
to find the actual smallest cover. This version roots the tree and stores two
answers for every vertex: what happens if the vertex is included and what
happens if it is left out.

The example uses the same graph for both vertex-cover methods. On this one the
matching approximation takes all four vertices, while the tree method only
needs two.

```bash
python3 -m graph_algorithms.tree_vertex_cover
python3 -m unittest graph_algorithms.test_tree_vertex_cover
```

## Independent sets and vertex covers

After the two vertex-cover examples, I wanted to check the connection with
independent sets. A set is independent when it never contains both ends of an
edge. This means its complement has to cover every edge.

The script checks all subsets of a small graph and finds both a largest
independent set and a smallest vertex cover. It also checks that their sizes
add up to the number of vertices. The exhaustive search gets slow quickly, so
this one is really only meant for small examples.

```bash
python3 -m graph_algorithms.independent_set_vertex_cover
python3 -m unittest graph_algorithms.test_independent_set_vertex_cover
```

## Trying different gradient descent step sizes

This is a one-dimensional gradient descent example with a quadratic whose
minimum is at `x = 1`. I ran the same update with a small step, one close to
the stability limit, and one just above it.

The small step settles down steadily. The step near the limit keeps crossing
over the minimum but still gets closer, while the too-large step slowly moves
away. The script prints the final values and saves a plot of all three runs.

```bash
python3 -m optimization.quadratic_gradient_descent
python3 -m unittest optimization.test_quadratic_gradient_descent
```

![Comparison of three gradient descent step sizes](optimization/quadratic_gradient_descent.png)

## Estimating an integral by averaging random heights

The pi/log notebook counted random points under a curve. This little follow-up
uses a different Monte Carlo trick: pick random x-values and average the
heights of `1/x` there. Multiplying by the interval width estimates the area
from 1 to 3, which is `ln(3)`.

The script prints estimates for a few sample sizes, a rough standard error,
and a midpoint-rule result for comparison. The random estimates do not have
to improve on every single run.

```bash
python3 -m monte_carlo.monte_carlo_integral
python3 -m unittest monte_carlo.test_monte_carlo_integral
```

## Learning a line with JAX

This is a first small JAX training example. There are only five made-up data
points and two things to learn: the slope and intercept of a line. JAX works
out the gradient of the squared error; the script then takes ordinary gradient
descent steps, like in the earlier quadratic example.

I also calculate the direct least-squares answer to check where the learning
loop ends up. The script prints the loss at the start, after 10 updates, and
after 80 updates. It is meant as a small setup to play with, not a serious
prediction model.

```bash
python3 -m pip install -r requirements.txt
python3 -m learning.jax_linear_regression
python3 -m unittest learning.test_jax_linear_regression
```

## Separating two groups with JAX

After fitting a line, I tried a similarly small classification example. The
data only has two features and two groups. The model learns two weights and an
intercept, then turns its score into a probability with the logistic function.

JAX calculates the gradient of the logistic loss for the learning loop. I also
checked that gradient with a small finite difference because it is quite easy
to get a sign wrong here. On the toy points the loss goes down and all eight
points end up on the expected side of the learned boundary.

```bash
python3 -m learning.jax_logistic_regression
python3 -m unittest learning.test_jax_logistic_regression
```

![Decision boundary learned by the small JAX classifier](learning/jax_logistic_regression.png)

## Picking from a probability table

This is a small discrete inversion sampling example. It makes cumulative
probabilities from four toy choices, then tries a plain scan and a binary
search on the same random numbers. The two searches agree, and the observed
shares from 10,000 picks are close to the probabilities I started with.

```bash
python3 -m monte_carlo.discrete_inversion.sampler
python3 -m unittest monte_carlo.discrete_inversion.test_sampler
```

There is a short [note with the example](monte_carlo/discrete_inversion/README.md).

## Fractional knapsack

This one fills a small bag by taking the items with the most value per unit of
weight first. Taking part of an item is allowed, so the last pick might be a
fraction. The script prints its choices and checks the final value with a
linear-programming solve on the same toy items.

```bash
python3 -m optimization.fractional_knapsack.knapsack
python3 -m unittest optimization.fractional_knapsack.test_knapsack
```

The [short note](optimization/fractional_knapsack/README.md) has the example's
result.

## Checking JAX derivatives

This is a small check of automatic differentiation on a function with two
inputs. JAX gives a gradient and a Hessian trace; the script also estimates
both by changing each input a little and compares the numbers. I added a
small repeated-call timing check too. It says which method was faster on that
run, without treating this tiny example as a general speed test.

```bash
python3 -m optimization.jax_derivatives.derivatives
python3 -m unittest optimization.jax_derivatives.test_derivatives
```

There is a [short note](optimization/jax_derivatives/README.md) beside the code.

## Continuous inversion sampling

This follows the probability-table sampler with two continuous examples. A
uniform random number goes through an inverse CDF to produce either an
exponential or a power-distribution sample. The script compares the sample
quartiles with the expected ones.

```bash
python3 -m monte_carlo.continuous_inversion.sampler
python3 -m unittest monte_carlo.continuous_inversion.test_sampler
```

The [short note](monte_carlo/continuous_inversion/README.md) explains the two
examples.

## Cliques and complement graphs

This continues the small independent-set experiment. The script makes the
complement of a graph by swapping present and missing edges, then checks that
a clique in the original graph is an independent set in the complement. It
keeps the vertex names unchanged so the connection is easy to see.

The largest clique is found by checking every subset, so this is just for
small graphs.

```bash
python3 -m graph_algorithms.clique_complement.checker
python3 -m unittest graph_algorithms.clique_complement.test_checker
```

There is a [short note](graph_algorithms/clique_complement/README.md) beside
the example.

## Finite-difference step sizes

This compares forward and centered estimates of the derivative of `sin(x)`.
It tries steps from `1e-1` down to `1e-16` and plots the absolute error. The
centered formula gets accurate more quickly, but both methods eventually get
worse when the subtraction runs into floating-point precision.

```bash
python3 -m optimization.finite_difference_accuracy.differences
python3 -m unittest optimization.finite_difference_accuracy.test_differences
```

![Forward and centered finite-difference errors](optimization/finite_difference_accuracy/finite_difference_accuracy.png)

There is a [short note](optimization/finite_difference_accuracy/README.md)
with the example.

## A product stopping time

This experiment multiplies uniform random numbers until the running product
falls below `exp(-2)`. It repeats this 20,000 times and compares the observed
stopping counts with the related Poisson probabilities. The sample mean and
variance should be near 3 and 2, but they move slightly from run to run. The
reworked version also saves a bar chart of the first eight probabilities.

```bash
python3 -m monte_carlo.product_stopping_time.simulation
python3 -m unittest monte_carlo.product_stopping_time.test_simulation
```

![Observed and calculated product stopping times](monte_carlo/product_stopping_time/stopping_count_probabilities.png)

There is a [short note](monte_carlo/product_stopping_time/README.md) with the
small calculation behind the comparison.

## Greedy interval scheduling

This picks a large set of non-overlapping activities by always choosing the
one that finishes first. The example also tries earliest-start and
shortest-duration rules, with a small counterexample for each one. A
brute-force search checks the result while the input is still tiny.

```bash
python3 -m optimization.interval_scheduling.scheduling
python3 -m unittest optimization.interval_scheduling.test_scheduling
```

There is a [short note](optimization/interval_scheduling/README.md) beside
the implementation.

## Symmetric and antisymmetric matrix parts

This splits a square matrix into `(A + A.T) / 2` and `(A - A.T) / 2`. The
example adds them back together, checks their transpose rules, and verifies
that `x.T @ K @ x` is zero for the antisymmetric part `K`.

```bash
python3 -m optimization.matrix_decomposition.decomposition
python3 -m unittest optimization.matrix_decomposition.test_decomposition
```

There is a [short note](optimization/matrix_decomposition/README.md) with the
formulas used in the check.

## Trying random cuts

This puts every vertex of a small weighted graph on one of two sides at
random. An edge adds to the cut when its endpoints land on different sides.
The example repeats this 5,000 times and compares the average and best result
with an exhaustive search on the same four vertices.

```bash
python3 -m optimization.random_cut.random_cut
python3 -m unittest optimization.random_cut.test_random_cut
```

There is a [short note](optimization/random_cut/README.md) beside the code.

## Checking a change of variables

This checks the chain rule for a function written as `G(x) = F(Mx)`. The
script calculates `M.T @ grad F(Mx)` directly and compares it with the
gradient from JAX. It uses one square matrix and one rectangular matrix so
the dimensions are a little easier to see.

```bash
python3 -m optimization.change_of_variables.gradients
python3 -m unittest optimization.change_of_variables.test_gradients
```

There is a [short note](optimization/change_of_variables/README.md) beside
the code.

## A tiny congruential generator

This implements the recurrence `x[n] = a*x[n-1] mod m` with deliberately
small numbers. With modulus `31`, multiplier `3` visits all 30 nonzero states,
while multiplier `2` repeats after only five. A successive-pairs plot puts
the two patterns beside each other.

```bash
python3 -m monte_carlo.congruential_generator.generator
python3 -m unittest monte_carlo.congruential_generator.test_generator
```

![Successive pairs from the two toy generators](monte_carlo/congruential_generator/successive_pairs.png)

There is a [short note](monte_carlo/congruential_generator/README.md) beside
the code.

## Scheduling jobs by deadline

This is a small maximum-lateness scheduling example. It orders jobs by their
deadlines, then records when each one finishes and how early or late it is.
On four toy jobs, the deadline order lowers the maximum lateness from `3` to
`1`, matching an exhaustive check of every order.

```bash
python3 -m optimization.maximum_lateness.scheduling
python3 -m unittest optimization.maximum_lateness.test_scheduling
```

There is a [short note](optimization/maximum_lateness/README.md) beside the
implementation.

## Picking a step with exact line search

This follows the fixed-step gradient descent example with a small
two-dimensional quadratic. Each update picks the best step along the
negative gradient. The script prints the objective values alongside a run
with a fixed step of `0.1`. See the [short note](optimization/exact_line_search/README.md)
for the formula and run command.

## Pairing random draws

This Monte Carlo experiment pairs each uniform draw with its reflection
`1 - u`. It estimates two integrals and checks how much the estimates vary
across repeated trials at the same function-evaluation budget.
See the [short note](monte_carlo/antithetic_variates/README.md) for the example.

# Picking a step with exact line search

The earlier quadratic example tried a few fixed step sizes. Here the step
size can change on each update. Start with a small quadratic
`f(x) = 0.5 * x.T @ A @ x` and move along the negative gradient `-g`.
Along that line the objective is a one-variable quadratic, so setting its
derivative to zero gives the step `(g @ g) / (g @ (A @ g))`.

The script compares eight updates using that rule with eight updates using a
fixed step of `0.1`. In this run the exact step sizes alternate between
about `0.111` and `0.976`. After eight updates the objective is about
`1.6e-12` with exact search and `0.185` with the fixed step. One test checks
the first exact step with a separate numerical minimization along the same
line.

```bash
python3 -m optimization.exact_line_search.quadratic
python3 -m unittest optimization.exact_line_search.test_quadratic
```

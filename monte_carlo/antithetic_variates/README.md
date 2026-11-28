# Pairing random draws

This follows the Monte Carlo integration example with one small change.
For each uniform draw `u`, evaluate the function at both `u` and `1 - u`.
Both points are uniform on `[0, 1]`, so the expected estimate stays the
same. For an increasing function, a high value in a pair comes with a low
one. That negative covariance can make the pair average steadier.

The demo estimates the integrals of `x**2` and `exp(x)` over `[0, 1]`.
Each method gets 200 function evaluations per trial. The ordinary method
uses 200 independent draws and the antithetic method uses 100 reflected pairs.
The script measures variance across 2,000 trials and prints the average
sample covariance within the pairs.

With seed 42, the paired estimates had about one eighth of the ordinary
variance for `x**2` and one thirty-second for `exp(x)`. The covariance
was negative in both cases.

```bash
python3 -m monte_carlo.antithetic_variates.experiment
python3 -m unittest monte_carlo.antithetic_variates.test_experiment
```

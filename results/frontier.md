| λ | run | F1 (95% CI) | searches/q (95% CI) | unsupported (95% CI) | on frontier |
|---|---|---|---|---|---|
| 0 | lambda_frontier-lam0 | 0.3725 [0.3568, 0.3868] (95% CI, n=4000) | 1.3197 [1.3030, 1.3350] (95% CI, n=4000) | 0.2450 [0.2304, 0.2584] (95% CI, n=3201) | yes |
| 0.02 | lambda_frontier-lam0.02 | 0.4030 [0.3884, 0.4175] (95% CI, n=4000) | 1.5515 [1.5330, 1.5690] (95% CI, n=4000) | 0.2474 [0.2330, 0.2620] (95% CI, n=3199) | yes |
| 0.05 | lambda_frontier-lam0.05 | 0.3693 [0.3554, 0.3828] (95% CI, n=4000) | 1.0312 [1.0257, 1.0365] (95% CI, n=4000) | 0.2416 [0.2287, 0.2566] (95% CI, n=3201) | yes |
| 0.1 | lambda_frontier-lam0.1 | 0.3510 [0.3371, 0.3644] (95% CI, n=4000) | 1.0225 [1.0175, 1.0277] (95% CI, n=4000) | 0.2625 [0.2474, 0.2772] (95% CI, n=3222) | yes |

```
Sweep diagnostics (4 points): NO TRADE-OFF MEASURED
  searches span 0.529, monotone down: False
  accuracy span 0.052, monotone down: False
  warning: searches per question do not fall as lambda rises - the retrieval penalty is not reaching the policy. Check it is in the composed reward and that lambda is large enough to matter against a correctness reward of 1.0. There is no trade-off to plot until this changes.
  warning: accuracy does not fall as lambda rises. This may be real - fewer but better-chosen searches - and would be the most interesting result here, which is why it needs saying out loud rather than plotting silently.
```

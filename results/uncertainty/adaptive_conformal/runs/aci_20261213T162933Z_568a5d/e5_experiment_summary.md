# AgriPrice-UQ — E5 Static vs Adaptive Conformal Inference (PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS)

- **Run ID:** `aci_20261213T162933Z_568a5d` (v`1.0.0-e5-aci`)
- **Governance Status:** `split_approved=False` | `D-08 = PROPOSED / OPEN`
- **Source Forecast Run:** `e1_20261213T094119Z_76261cc7_9e364c` (`primary_base_model=pooled_lgbm`)
- **Pre-260 Dev Boundaries:** `train=[0, 155]`, `cal_pool=[156, 207]`, `gamma_val=[208, 259]` (`max_seq_idx_accessed=259`)
- **Selected Global Gamma:** `0.02` (`gamma_selection_scope=global_pooled_dev`, `alpha_state_scope=per_series`)
- **Theoretical Caveat:** Because fixed `52`-residual pools clamp conformal ranks strictly inside `[1, 52]`, this ACI implementation does not automatically inherit unclipped Gibbs & Candès (2021) asymptotic coverage guarantees.

## Development Gamma Selection (`208..259`)

| Gamma | Coverage | Abs Cov Error | Mean Width | Mean Interval Score | Alpha `[min, max]` | Upper Saturation Count |
| ---: | ---: | ---: | ---: | ---: | --- | ---: |
| 0.020 | 0.907624 | 0.007624 | 97.5089 | 131.3856 | [0.0200, 0.2020] | 37 |
| 0.050 | 0.896978 | 0.003022 | 94.7250 | 132.0073 | [-0.0550, 0.3200] | 236 |
| 0.010 | 0.912431 | 0.012431 | 100.9206 | 132.5040 | [0.0310, 0.1510] | 3 |
| 0.005 | 0.915064 | 0.015064 | 102.9643 | 133.3902 | [0.0655, 0.1255] | 0 |

## Static vs Adaptive Test Comparison (`delta = adaptive - static`, `312..363`)

| Model | Regime | N | Cov (Static) | Cov (ACI) | Delta Cov | Width (Static) | Width (ACI) | Delta Width | IS (Static) | IS (ACI) | Delta IS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pooled_lgbm` | `All` | 8736 | 0.899954 | 0.899611 | -0.000343 | 102.7522 | 101.6174 | -1.1348 | 153.5091 | 152.1913 | -1.3178 |
| `pooled_lgbm` | `Maha` | 5208 | 0.884217 | 0.884025 | -0.000192 | 102.7522 | 101.5877 | -1.1645 | 168.8823 | 167.9204 | -0.9619 |
| `pooled_lgbm` | `Yala` | 3528 | 0.923186 | 0.922619 | -0.000567 | 102.7522 | 101.6613 | -1.0909 | 130.8155 | 128.9720 | -1.8435 |
| `pooled_lgbm` | `Low Volatility` | 4158 | 0.907407 | 0.897787 | -0.009620 | 97.3477 | 91.1064 | -6.2413 | 140.5479 | 139.3416 | -1.2063 |
| `pooled_lgbm` | `High Volatility` | 4578 | 0.893185 | 0.901267 | +0.008082 | 107.6609 | 111.1641 | +3.5032 | 165.2813 | 163.8620 | -1.4193 |

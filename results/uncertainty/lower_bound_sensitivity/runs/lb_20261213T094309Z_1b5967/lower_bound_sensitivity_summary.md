# AgriPrice-UQ — Static Conformal Lower-Bound Sensitivity (PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS)

- **Run ID:** `lb_20261213T094309Z_1b5967` (v`1.0.0-lower-bound-sensitivity`)
- **Source Forecast Run ID:** `e1_20261213T094119Z_76261cc7_9e364c`
- **Primary Base Forecaster (`OPEN`):** `pooled_lgbm`
- **Comparison (`D-06`):** `preserve_and_count` (`[yhat - q, yhat + q]`) vs `zero_clipped` (`[max(0, yhat - q), yhat + q]`)
- **Trade-off Note:** Zero clipping enforces non-negativity of retail price bounds (`LKR/kg >= 0`), reduces interval width and Winkler interval score whenever `lower_raw < 0` and observed prices are non-negative, and leaves `upper` and calibration quantiles unchanged — at the cost of breaking residual-symmetry around `yhat` and shifting `signed_coverage_error` when `lower_raw < 0 <= actual`. Proposed default policy in `configs/e2_static_conformal.yaml` remains `preserve_and_count` (`OPEN`).

## Overall Test Comparison (`delta = zero_clipped - raw_symmetric`)

| Model | N | Clipped N | Cov (Raw) | Cov (Clipped) | Delta Cov | Width (Raw) | Width (Clipped) | Delta Width | IS (Raw) | IS (Clipped) | Delta IS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `naive` | 8736 | 89 | 0.913576 | 0.913576 | +0.000000 | 107.1169 | 106.9711 | -0.1458 | 149.8759 | 149.7301 | -0.1458 |
| `pooled_lgbm` | 8736 | 63 | 0.899954 | 0.899954 | +0.000000 | 102.7522 | 102.5892 | -0.1630 | 153.5091 | 153.3461 | -0.1630 |
| `seasonal_naive` | 8736 | 2117 | 0.873626 | 0.873626 | +0.000000 | 246.1376 | 229.8299 | -16.3077 | 320.9087 | 304.6010 | -16.3077 |
| `statistical_single` | 8736 | 86 | 0.908768 | 0.908768 | +0.000000 | 107.2986 | 107.1469 | -0.1517 | 149.9331 | 149.7814 | -0.1517 |

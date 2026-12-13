# AgriPrice-UQ — Development-Only Entity-Feature Sensitivity (PROPOSED PROTOCOL — DIAGNOSTIC RESEARCH RESULTS)

- **Run ID:** `es_20261213T094241Z_55ac0f` (v`1.0.0-dev-entity-sensitivity`)
- **Strictly Pre-Test Window:** `sequential_index` `0..259` (`max_seq_idx_accessed = 259`, `test_period_touched = False`)
- **Development Fit Window:** `0..233` | **Dev Eval Targets:** `234..259` (`26` folds × `168` series = `4368` pairs)
- **Decision Reference:** `D-03` (`configs/e1_point_baselines.yaml` unchanged; `include_entity_features` remains configurable/OPEN without supervisor sign-off).

## Overall Development Performance (`delta = entity_true - entity_false`)

| Condition | Mean MAE | Median MAE | Mean MASE | Median MASE | Mean RMSE | Mean sMAPE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `entity_false` | 20.0136 | 14.6772 | 1.3766 | 1.2520 | 27.0198 | 10.1913 |
| `entity_true` | 19.9179 | 14.4675 | 1.3600 | 1.2445 | 26.7661 | 10.1493 |
| `delta_true_minus_false` | -0.0957 | -0.2097 | -0.0166 | -0.0075 | -0.2537 | -0.0420 |

- **Series MAE comparison (`entity_true` vs `entity_false`):** `104` improved (`delta_mae < 0`), `64` worsened (`delta_mae > 0`), `0` tied.
- **Selected params (`entity_false`):** `{'n_estimators': 150, 'learning_rate': 0.05, 'num_leaves': 15, 'min_child_samples': 20, 'subsample': 0.8, 'colsample_bytree': 0.8}`
- **Selected params (`entity_true`):** `{'n_estimators': 150, 'learning_rate': 0.05, 'num_leaves': 15, 'min_child_samples': 20, 'subsample': 0.8, 'colsample_bytree': 0.8}`

# Notice: Superseded Legacy Outputs in This Folder

The flat files in `results/forecasting/e1/` (created under commit `bea990a`) were generated prior to reconciliation with `AgriPrice-UQ_Project_Bible.pdf` and `AgriPrice-UQ_Master_Project_Context_and_AI_Instructions_v2.pdf`.

Those earlier outputs are **invalidated / superseded** for final thesis reporting because:
1. They evaluated `horizon = 4, origin_step = 4` instead of the approved **1-week-ahead (`horizon = 1, origin_step = 1`)** E1 task.
2. They refitted statistical parameters on rolling/expanding calibration and test windows (`2018`/`2019`) and tuned hyperparameters on `2018` (`calibration` block) instead of fitting once on training data and tuning strictly inside the training window.
3. They omitted **Pooled LightGBM (`E1.4`)** and evaluated unapproved model/target variants (8 statistical models + `mean_farmer_price`).

Updated 1-week-ahead E1 runs write into versioned subdirectories under `results/forecasting/e1/runs/<run_id>/` and require supervisor confirmation of the chronological split boundaries (`split_approved: true` in `configs/e1_point_baselines.yaml`) before producing official final E1 experimental results.

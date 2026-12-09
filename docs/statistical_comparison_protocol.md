# Proposed Statistical Comparison Protocol: Paired Calendar-Week Block Bootstrap

**Status:** `PROPOSED / DIRECTED` · **Implementation Status:** `NOT DONE` (Deferred to a subsequent increment; do **not** claim statistical significance until implemented and run.)

## 1. Why Standard i.i.d. Tests Are Invalid Here
Weekly agricultural prices across `168` vegetable-market series exhibit strong **contemporaneous cross-sectional correlation** (shared weather, transport fuel, and market shocks within the same calendar week `t`) as well as **serial autocorrelation** across adjacent weeks `t, t+1`. Treating `(series, week)` prediction rows as independent observations artificially inflates effective sample size and invalidates standard paired *t*-tests or binomial tests.

## 2. Unit of Resampling & Common Comparison Keys
- **Common Alignment Key:** Before pairing Method A (e.g., `calibration_budget=26` or `ACI`) against Method B (e.g., `calibration_budget=52` or `Static Conformal`), inner-join predictions strictly on `(vegetable_type, retail_market, origin_seq_idx, target_seq_idx)`.
- **Contemporaneous Block Preservation:** Resample **calendar weeks** (`target_seq_idx`) across contiguous overlapping/circular blocks of consecutive weeks. Every sampled calendar week pulls in **all** eligible series observed in that week simultaneously, preserving cross-market and cross-vegetable dependence.
- **Series-Cluster Sensitivity:** Alongside calendar-week blocks, record series-level dispersion across all `168` `(vegetable_type, retail_market)` pairs cleanly.

## 3. Primary Comparison Metrics & Paired Effect-Size Definitions
For two methods $A$ and $B$ evaluated on identical common `(i, t)` pairs over a domain $\mathcal{D}$ (Overall, Maha, Yala, Low Volatility, High Volatility):
1. **Empirical Coverage Difference ($\Delta \text{Cov}$):**
   $$\Delta \text{Cov} = \frac{1}{|\mathcal{D}|} \sum_{(i,t) \in \mathcal{D}} \left(\mathbb{I}_{i,t}^{(A)} - \mathbb{I}_{i,t}^{(B)}\right), \quad \mathbb{I}_{i,t} = \mathbf{1}\{\text{lower}_{i,t} \le y_{i,t} \le \text{upper}_{i,t}\}$$
2. **Absolute Calibration Error Difference ($\Delta |\text{Cov} - 0.90|$):**
   $$\Delta |\text{Cov} - 0.90| = \left|\text{Cov}^{(A)} - 0.90\right| - \left|\text{Cov}^{(B)} - 0.90\right|$$
3. **Mean Interval Width Difference ($\Delta \text{Width}$):**
   $$\Delta \text{Width} = \frac{1}{|\mathcal{D}|} \sum_{(i,t) \in \mathcal{D}} \left(w_{i,t}^{(A)} - w_{i,t}^{(B)}\right), \quad w_{i,t} = \text{upper}_{i,t} - \text{lower}_{i,t}$$
4. **Mean Winkler Interval Score Difference ($\Delta \text{IS}$):**
   $$\Delta \text{IS} = \frac{1}{|\mathcal{D}|} \sum_{(i,t) \in \mathcal{D}} \left(\text{IS}_{i,t}^{(A)} - \text{IS}_{i,t}^{(B)}\right)$$
   *(Negative $\Delta \text{IS}$ favours Method $A$.)*

## 4. Block-Length Selection (Development-Only)
- Block length $L \in \mathbb{N}$ must be chosen strictly inside pre-test data (`0..259` or `2018` residual error autocorrelation diagnostics, **never** tuned on `2019` test outcomes), using e.g. Politis-White / Hall-Horowitz-Jing automatic block length or ACF lag cutoff where series error autocorrelation becomes negligible, subject to clear upper bounds relative to test window size.

## 5. Random Seed, Replicates & Missing-Pair Handling
- **Random Seed:** Fixed deterministic seed `random_seed = 42` (`numpy.random.Generator(PCG64(42))`).
- **Bootstrap Replicates:** $B = 2{,}000$ replicates (minimum $2{,}000$) for percentile / BCa $95\%$ confidence intervals and two-sided empirical bootstrap *p*-values.
- **Missing-Pair Handling:** If either Method $A$ or Method $B$ lacks a valid forecast at `(i, t)`, exclude that `(i, t)` pair from **both** methods symmetrically and log excluded counts explicitly; never impute missing interval predictions.

## 6. Small-Sample & Multiple-Comparison Limitations
- The proposed `2019` test window contains only `52` total weeks (`~31` weeks in `Maha`, `~21` weeks in `Yala`), limiting the number of independent temporal blocks (e.g., with $L=4$, only `5`–`13` non-overlapping blocks per split/regime). Bootstrap CIs with fewer than `15` effective temporal blocks must be reported with an explicit small-sample caveat.
- Across `4` regimes (`Maha`, `Yala`, `Low Volatility`, `High Volatility`) and multiple models, unadjusted $95\%$ intervals incur elevated family-wise error risk. Report exact unadjusted *p*-values and Holm-Bonferroni adjusted *p*-values clearly, and refrain from binary significance overclaims when temporal block counts are small.

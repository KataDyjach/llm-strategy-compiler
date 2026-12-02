# Task specifications, information level A

Rendered from reference_pipeline/frozen2_a_served.json, the texts served to the model in the code generation stage.

## row01: Bond age (supplied)

```json
[
 "Use the supplied bond age in years."
]
```

## row02: Coupon (generated)

```json
[
 "Report the bond’s annual issue coupon in percent of face value."
]
```

## row03: Face value (supplied)

```json
[
 "Use the supplied amount outstanding in thousands of USD."
]
```

## row04: Book-to-price (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Divide book equity including preferred stock by current company equity market value. Express both amounts in millions of USD."
]
```

## row05: Debt-to-EBITDA (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Divide gross short- and long-term debt by EBITDA."
]
```

## row06: Duration (supplied)

```json
[
 "Use the supplied signal-date spread duration in years."
]
```

## row07: Mom. 6m equity (generated)

```json
[
 "For the PERMNO linked in month t, measure momentum from monthly stock total returns (MthRet) over the five calendar months t−5 through t−1. Require an observed return in all five preceding months."
]
```

## row08: Earnings-to-price (generated)

```json
[
 "At each observation month end use the newest fiscal quarter that has become usable. A quarter becomes usable on its report date if that date is on or after quarter end. If the report date is missing or earlier, use four months after quarter end. Use that quarter for six calendar months counting its first usable month; after that the quarterly inputs are missing until a newer quarter becomes usable. An older quarter that becomes usable later is never used in place of a newer one. If no quarter has become usable, the quarterly inputs are missing.",
 "Earnings-to-price = (net income summed over the most recent four fiscal-quarter positions, requiring all four) / current company equity market value in the same units."
]
```

## row09: Equity market cap. (generated)

```json
[
 "Measure the issuer’s monthly equity market capitalisation from the supplied stock data. Report thousands of USD."
]
```

## row10: Equity volatility (generated)

```json
[
 "Estimate annualised equity volatility from the issuer’s daily stock-return history. End the window on the latest usable trading day strictly before the calendar month end. Include observations after the date 180 calendar days before the window end, through the window end itself. Require at least two observations."
]
```

## row11: Firm total debt (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Sum short- and long-term debt, excluding minority interest. Report millions of USD."
]
```

## row12: Mom. 6m (generated)

```json
[
 "Measure the bond’s momentum from its monthly total returns over calendar months t−5 through t−1. Require observed total returns in those five months.",
 "Use ret_vw for the bond’s monthly total return."
]
```

## row13: Mom. 6m industry (generated)

```json
[
 "In each month subtract the industry average of supplied bond momentum for the bond’s industry from its own supplied bond momentum."
]
```

## row14: Mom. 6m x ratings (generated)

```json
[
 "Multiply the supplied bond momentum by the supplied numerical issue rating for the same bond-month."
]
```

## row15: Book leverage (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Book leverage = (book equity + gross short- and long-term debt + minority interest − cash − inventories) / book equity excluding preferred stock."
]
```

## row16: Market leverage (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Market leverage = (current company equity market value + gross short- and long-term debt + minority interest + preferred stock − cash − inventories) / current company equity market value."
]
```

## row17: Turnover volatility (generated)

```json
[
 "At each observation month end use the newest fiscal quarter that has become usable. A quarter becomes usable on its report date if that date is on or after quarter end. If the report date is missing or earlier, use four months after quarter end. Use that quarter for six calendar months counting its first usable month; after that the quarterly inputs are missing until a newer quarter becomes usable. An older quarter that becomes usable later is never used in place of a newer one. If no quarter has become usable, the quarterly inputs are missing.",
 "Calculate quarterly turnover as sales divided by total assets. Calculate rolling standard deviations over windows of up to 80 fiscal-quarter positions, requiring at least ten observed ratios."
]
```

## row18: Spread (supplied)

```json
[
 "Use the supplied signal-date option-adjusted spread in decimals."
]
```

## row19: Operating leverage (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Divide sales less EBITDA by that EBITDA."
]
```

## row20: Profitability (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "For a nonfinancial issuer, profitability = (sales − cost of goods sold) / total assets.",
 "For a financial issuer, profitability = (sales − total expenses + depreciation) / shareholders’ equity excluding preferred stock."
]
```

## row21: Profitability change (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "For a nonfinancial issuer, profitability = (sales − cost of goods sold) / total assets.",
 "For a financial issuer, profitability = (sales − total expenses + depreciation) / shareholders’ equity excluding preferred stock.",
 "Subtract the issuer’s profitability five fiscal years earlier from its profitability in the current fiscal year. Require both exact fiscal years and both profitability values."
]
```

## row22: Rating (generated)

```json
[
 "Use each bond’s issue rating on a numerical scale from 1 for S&P AAA to 22 for default."
]
```

## row23: Distance-to-default (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "At each observation month end use the newest fiscal quarter that has become usable. A quarter becomes usable on its report date if that date is on or after quarter end. If the report date is missing or earlier, use four months after quarter end. Use that quarter for six calendar months counting its first usable month; after that the quarterly inputs are missing until a newer quarter becomes usable. An older quarter that becomes usable later is never used in place of a newer one. If no quarter has become usable, the quarterly inputs are missing.",
 "Estimate one-year structural distance to default using the issuer’s debt, current equity value, annualised equity volatility and expected annual equity return. Use the supplied three equity inputs directly."
]
```

## row24: Bond skewness (generated)

```json
[
 "Measure skewness of the bond’s monthly total returns over the 60 calendar months ending at t.",
 "Use ret_vw for the bond’s monthly total return.",
 "Within the stated calendar window require at least 12 observed monthly returns. A shorter history qualifies once it meets this minimum."
]
```

## row25: Mom. 6m log(Spread) (generated)

```json
[
 "Subtract the logarithm of current decimal OAS from the logarithm of decimal OAS six calendar months earlier. Require observed OAS at both exact calendar months."
]
```

## row26: Spread-to-D2D (generated)

```json
[
 "The supplied default probability pd_naive is the standard normal cumulative probability evaluated at minus the distance to default. Measure OAS relative to that default probability, as a ratio. Report the sign of that ratio times the natural logarithm of (1 + its absolute value)."
]
```

## row27: Bond volatility (generated)

```json
[
 "Measure the standard deviation of monthly bond total returns over the 24 calendar months ending at t.",
 "Use ret_vw for the bond’s monthly total return.",
 "Within the stated calendar window require at least 12 observed monthly returns. A shorter history qualifies once it meets this minimum."
]
```

## row28: Value-at-risk (generated)

```json
[
 "Use the bond’s monthly credit excess returns over the 36 calendar months ending at t. Subtract the historical panel Treasury return tret from ret_vw for each month. Return the second-lowest observed credit return.",
 "Within the stated calendar window require at least 12 observed monthly returns. A shorter history qualifies once it meets this minimum."
]
```

## row29: VIX beta (generated)

```json
[
 "For each bond, regress its monthly total return on Mkt-RF, SMB, HML, supplied DEF and TERM, a current-month regressor derived from VIX and its one-calendar-month lag. Estimate a separate coefficient for each regressor. Use up to 60 calendar months ending in the characteristic month and require at least 12 observations complete on the return and every regressor. VIX beta = coefficient on the current VIX regressor + coefficient on the lagged VIX regressor.",
 "Use ret_vw for the bond’s monthly total return."
]
```

## L2: Panel preparation (level)

```json
[
 "Reconstruct the combined universe of the ICE BofA US Corporate Index (C0A0) and the ICE BofA US High Yield Index (H0A0) for each formation month from the supplied bond and issue data. Historical constituent lists are unavailable.",
 "Use return months August 2003 through September 2020. For each bond, join the 29 characteristics from the immediately preceding calendar month, starting with July 2003.",
 "Compute the unscaled credit excess return r_exc as ret_vw minus the supplied base.tret for the return month. Require an observed r_exc and all 29 lagged characteristics. Screen OAS on unranked lagged values. Keep OAS from 50 to 2,000 basis points inclusive and spread duration of at least 0.25 years.",
 "Define scale_den(i,t) = max(DtS(i,t−1), 0.25) and r_dts(i,t) = r_exc(i,t) / scale_den(i,t), where DtS(i,t−1) is proportional to spread duration times OAS in the preceding month. Write scale_den and r_dts in the output.",
 "Rank each of the 29 lagged characteristics within each return month on a centred scale from −0.5 to +0.5. Write the ranked characteristics, including OAS and spread duration. The constant enters at estimation."
]
```

## L3: IPCA estimation (level)

```json
[
 "Append a constant of one to the 29 prepared characteristics. For each fit use one 30-by-5 matrix Γ. With Z denoting a month’s instrument matrix, set the bond loadings to ZΓ.",
 "In month s, the vector y_s contains the scaled bond returns. The instrument matrix Z_s has one row for each of the N_s bonds and 30 columns, including the constant. Minimise the sum over training months s of ||y_s − Z_s Γ f_s||². Each bond-month enters the sum once. Estimate a single Γ per fit and one five-element factor vector f_s per month. Use unpenalised alternating least squares. Given Γ, estimate each month’s factors by cross-sectional least squares on Z_s Γ through the origin. Given the factors, estimate Γ by pooled least squares with no separate intercept.",
 "Identify the solution by requiring Γ transpose times Γ to equal the identity, the unconditional second-moment matrix of the factors to be diagonal in descending order, and each factor mean to be nonnegative.",
 "Use August 2003 through July 2006 for the first training window. Forecast August 2006 through September 2020, adding one observed month before each subsequent forecast. For forecast month t, compute the bond loading matrix D_t = Z_t Γ_t using Γ_t fitted solely on months before t. Compute expected_t = D_t × mean_training(f_s). For realised outcomes, estimate f_real,t by least squares of y_t on D_t through the origin and compute fitted_t = D_t f_real,t. The actual column is y_t, the scaled return r_dts.",
 "Fit the model separately over all 206 months to produce the in-sample outputs."
]
```

## L4: Spread and tangency portfolios (level)

```json
[
 "Each forecast month, buy the top quintile of expected bond returns and short the bottom quintile. Let N_long and N_short be the numbers of bonds in the long and the short leg. Allocate +1/N_long to each long holding and −1/N_short to each short holding. The unsmoothed spread payoff is the mean realised r_dts in the long leg minus the mean realised r_dts in the short leg.",
 "Form the maximum-Sharpe combination of the five factors from their training means and covariance. Scale the factor weights each month to 1% monthly volatility under the training covariance. The unsmoothed gross tangency return is the weighted sum of the realised factor returns.",
 "Use D_t = Z_t Γ_t, including the constant in Z_t, to form the bond loadings of each forecast month. The five tangency factor weights form the vector q_t. The realised factor vector f_real,t is obtained by applying the factor-mimicking map H_t to the realised bond returns in the cross-sectional regression. The target tangency bond book is H_t transpose times q_t. Its unsmoothed gross payoff equals q_t transpose times f_real,t.",
 "For both portfolios use bond weights on scaled returns for gross returns, smoothing, turnover and costs. Report γ = 0, 0.1, …, 0.9; γ = 0 is the primary unsmoothed portfolio. For each held bond, w_smooth(i,t) = (1 − γ) w_target(i,t) + γ w_smooth(i,t−1) and, in the portfolio’s first month, w_smooth(i,first) = w_target(i,first). For each book, gross_t = Σ_i w_smooth(i,t) × r_dts(i,t). At γ = 0 this uses the target weights.",
 "For books u and v in adjacent months, raw(u,v) = Σ_i |v_i − u_i|. Cost = 0.00189 × raw(u,v). Reported turnover averages raw(u,v) / Σ_i |u_i| across transitions, where u is the earlier book. Report annualised gross and net Sharpe ratios for each portfolio and smoothing value. Use all 170 forecast months for gross Sharpe."
]
```

## L5:  (chain)

```json
[
 "Chain the 25 generated characteristic modules within one arm and run its L2, L3 and L4 programs in sequence. Use generated company market value, bond momentum, issue rating and distance to default wherever they feed another module, including Φ(−DD). Retain the four supplied characteristics and the other fixed inputs. L5 has no separate generation prompt."
]
```

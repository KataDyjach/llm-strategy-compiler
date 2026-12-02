# Task specifications, information level B

Rendered from reference_pipeline/frozen2_b_served.json, the texts served to the model in the code generation stage.

## row01: Bond age (supplied)

```json
[
 "Use the supplied bond age in years.",
 "Age in years = (last trade date in the month − FISD offering date) in days / 365.25. The offering date comes from MERGEDISSUE.OFFERING_DATE."
]
```

## row02: Coupon (generated)

```json
[
 "Report the bond’s annual issue coupon in percent of face value.",
 "Report the coupon fixed at issuance.",
 "Read coupon from the matched FISD issue record for every bond-month.",
 "Return missing when there is no matching issue or its coupon is missing.",
 "Match the panel bond to the FISD issue by complete_cusip. Use the first matching issue record in file order."
]
```

## row03: Face value (supplied)

```json
[
 "Use the supplied amount outstanding in thousands of USD.",
 "The supplied face value is the latest positive FISD amount outstanding dated on or before the month’s last trade. For the same CUSIP and effective date retain the largest amount. If there is no eligible history entry, use the offering amount, selecting the largest offering amount across duplicate issue records. The monthly panel stores the result rounded to whole thousands of USD."
]
```

## row04: Book-to-price (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Divide book equity including preferred stock by current company equity market value. Express both amounts in millions of USD.",
 "Include preferred stock in book equity exactly once.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "At the fiscal period end, use USD per unit of reporting currency. For USD set FX to one. For another currency c, use the month’s first observed GBP-to-USD quote divided by its first observed GBP-to-c quote from exratm. A missing required quote gives missing FX.",
 "For preferred stock, use the first available value from pstkrv, pstkl and pstk, in that order. If all three are missing, use zero. For book equity including preferred stock, use seq if available, otherwise ceq + preferred stock, otherwise at − lt. Require positive book equity.",
 "Convert the supplied company equity market value from thousands to millions of USD by dividing mcap by 1,000. If mcap is zero or missing, return missing. Book-to-price = (book equity including preferred stock × fiscal year-end exchange rate) / company equity market value in millions of USD."
]
```

## row05: Debt-to-EBITDA (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Divide gross short- and long-term debt by EBITDA.",
 "Use the same reporting currency for debt and EBITDA.",
 "Include financial issuers.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "For total debt, add dlc and dltt when both are available. If only one is available, use that amount. If both are missing, total debt is missing. For positive reported annual ebitda, calculate debt-to-EBITDA = total debt / ebitda."
]
```

## row06: Duration (supplied)

```json
[
 "Use the supplied signal-date spread duration in years.",
 "For the supplied spread duration, reprice the bond at the solved decimal OAS and at spreads one basis point (0.0001 in decimal spread) below and above it, including the embedded call in each price. Duration = (price at the lower spread − price at the higher spread) / (2 × 0.0001 × price at the solved OAS). Use the OAS calculation’s signal-date market price, coupon schedule, maturity, call horizon and latest curve available by the yield signal date. Store duration at panel month end.",
 "The Hull-White model uses mean reversion 0.05 and rate volatility 0.01 and revalues the call at both bumps, with scheduled par calls priced at 100. Durations outside [0, 40] years are missing."
]
```

## row07: Mom. 6m equity (generated)

```json
[
 "For the PERMNO linked in month t, measure momentum from monthly stock total returns (MthRet) over the five calendar months t−5 through t−1. Require an observed return in all five preceding months.",
 "Require an observation in the stock file at t.",
 "For each PERMNO and calendar month of MthCalDt, keep the first stock record in input order, with the main extract preceding the supplements.",
 "Momentum is the sum of the five monthly returns."
]
```

## row08: Earnings-to-price (generated)

```json
[
 "At each observation month end use the newest fiscal quarter that has become usable. A quarter becomes usable on its report date if that date is on or after quarter end. If the report date is missing or earlier, use four months after quarter end. Use that quarter for six calendar months counting its first usable month; after that the quarterly inputs are missing until a newer quarter becomes usable. An older quarter that becomes usable later is never used in place of a newer one. If no quarter has become usable, the quarterly inputs are missing.",
 "Earnings-to-price = (net income summed over the most recent four fiscal-quarter positions, requiring all four) / current company equity market value in the same units.",
 "Sum net income in one reporting currency.",
 "Retain negative earnings.",
 "Convert the sum to USD at the latest quarter-end exchange rate, using one for USD.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "Discard quarterly records with a missing quarter-end date, fiscal year or fiscal quarter. Combine records of the same GVKEY and quarter-end date item by item. Take the first observed value of each item, including the report date, giving records with observed cogsq priority and using file order within each priority. Take the fiscal year and fiscal quarter of the combined record from the first record in that order.",
 "At the fiscal period end, use USD per unit of reporting currency. For USD set FX to one. For another currency c, use the month’s first observed GBP-to-USD quote divided by its first observed GBP-to-c quote from exratm. A missing required quote gives missing FX.",
 "Use niq for net income. Calculate (four-quarter NIQ sum × FX) / (mcap / 1,000), where FX is USD per unit of reporting currency and mcap is the supplied market value in thousands of USD. A zero or missing mcap gives a missing result. A missing four-quarter sum at the newest usable quarter also gives a missing result; do not fall back to an earlier quarter.",
 "Index fiscal quarters by 4 × fyearq + fqtr. Order window positions and the newest usable quarter by this index, not by quarter-end date, breaking ties by quarter-end date. Preserve missing positions as gaps. When distinct quarter-end dates share a fiscal label, count each as a successive position in date order."
]
```

## row09: Equity market cap. (generated)

```json
[
 "Measure the issuer’s monthly equity market capitalisation from the supplied stock data. Report thousands of USD.",
 "After removing duplicate security-months, sum positive MthCap across securities of the month’s linked PERMCO with SecurityType equal to EQTY or missing. If this total is unavailable, use the MthCap of the month’s linked PERMNO regardless of its security type or sign.",
 "For each PERMNO and calendar month of MthCalDt, keep the first stock record in input order, with the main extract preceding the supplements."
]
```

## row10: Equity volatility (generated)

```json
[
 "Estimate annualised equity volatility from the issuer’s daily stock-return history. End the window on the latest usable trading day strictly before the calendar month end. Include observations after the date 180 calendar days before the window end, through the window end itself. Require at least two observations.",
 "Require a monthly CRSP observation for the linked stock in the characteristic month.",
 "Require the window end to be within ten calendar days of the day before the calendar month end.",
 "Calculate the daily market-adjusted stock return as DlyRet − vwretd, subtracting the CRSP value-weighted market return with coefficient one. For duplicate observations of a PERMNO and trading day, keep the first observed difference. Use trading days with an observed difference to determine the window end. Equity volatility = √252 × sample standard deviation of the daily differences in that window. Divide the sum of squared deviations by the number of differences minus one when computing the sample variance."
]
```

## row11: Firm total debt (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Sum short- and long-term debt, excluding minority interest. Report millions of USD.",
 "Use annual short- and long-term debt.",
 "Report millions of USD using the fiscal year-end exchange rate, or one for USD.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "At the fiscal period end, use USD per unit of reporting currency. For USD set FX to one. For another currency c, use the month’s first observed GBP-to-USD quote divided by its first observed GBP-to-c quote from exratm. A missing required quote gives missing FX.",
 "Use dlc for short-term debt and dltt for long-term debt. Add both when observed, use the observed amount when exactly one is available, and return missing when neither is available. Multiply the debt sum in millions of reporting currency by USD per unit of reporting currency."
]
```

## row12: Mom. 6m (generated)

```json
[
 "Measure the bond’s momentum from its monthly total returns over calendar months t−5 through t−1. Require observed total returns in those five months.",
 "Use ret_vw for the bond’s monthly total return.",
 "Require an observed total return at t.",
 "A missing Treasury return does not invalidate an observed total return.",
 "Momentum is the sum of the five monthly returns."
]
```

## row13: Mom. 6m industry (generated)

```json
[
 "In each month subtract the industry average of supplied bond momentum for the bond’s industry from its own supplied bond momentum.",
 "Use the bond’s dated FF17 industry.",
 "Use panel bonds from all issuer domiciles.",
 "For each eligible bond in the industry and month, set its weight to max(face value, 0) + 10⁻¹². The industry mean is the sum of weight × supplied momentum across eligible bonds divided by their total weight. Industry-adjusted momentum = the bond’s supplied momentum − this industry mean. Require observed momentum, industry and face value for the bond and each contributor. Return missing for a bond missing any of these inputs.",
 "The supplied momentum sums monthly returns. The supplied FF17 classification uses the latest available nonmissing historical SICH from a fiscal year ending at least six months earlier. If none exists, it uses positive SICCD of the linked stock in the observation month. An observed code outside the mapped ranges maps to Other; no code gives a missing industry.",
 "Include the issuer’s own bonds in the industry mean."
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
 "Book leverage = (book equity + gross short- and long-term debt + minority interest − cash − inventories) / book equity excluding preferred stock.",
 "Add, subtract and divide in the same reporting currency.",
 "Add book equity including preferred stock once.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "For preferred stock, use the first available value from pstkrv, pstkl and pstk, in that order. If all three are missing, use zero. For book equity including preferred stock, use seq if available, otherwise ceq + preferred stock, otherwise at − lt. For book equity excluding preferred stock, use seq − preferred stock if available, otherwise ceq, otherwise at − lt − preferred stock.",
 "For total debt, add dlc and dltt when both are available. If only one is available, use that amount. If both are missing, total debt is missing. Use mib for minority interest, che for cash and invt for inventories. Use zero for missing mib or invt. A missing che gives a missing result.",
 "Book leverage = (book equity including preferred stock + total debt + minority interest − cash − inventories) / book equity excluding preferred stock. Require positive book equity excluding preferred stock."
]
```

## row16: Market leverage (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Market leverage = (current company equity market value + gross short- and long-term debt + minority interest + preferred stock − cash − inventories) / current company equity market value.",
 "Convert the annual accounting terms into the same units and currency at fiscal year-end FX, using one for USD.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "At the fiscal period end, use USD per unit of reporting currency. For USD set FX to one. For another currency c, use the month’s first observed GBP-to-USD quote divided by its first observed GBP-to-c quote from exratm. A missing required quote gives missing FX.",
 "For preferred stock, use the first available value from pstkrv, pstkl and pstk, in that order. If all three are missing, use zero. For total debt, add dlc and dltt when both are available. If only one is available, use that amount. If both are missing, total debt is missing. Use mib for minority interest, che for cash and invt for inventories. Use zero for missing mib or invt. A missing che gives a missing result.",
 "Convert the supplied company equity market value from thousands to millions of USD by dividing mcap by 1,000. If mcap is zero or missing, return missing. Convert (total debt + minority interest + preferred stock − cash − inventories) to millions of USD at the fiscal year-end exchange rate. Add this converted amount to company equity market value in millions of USD, then divide by that same market value."
]
```

## row17: Turnover volatility (generated)

```json
[
 "At each observation month end use the newest fiscal quarter that has become usable. A quarter becomes usable on its report date if that date is on or after quarter end. If the report date is missing or earlier, use four months after quarter end. Use that quarter for six calendar months counting its first usable month; after that the quarterly inputs are missing until a newer quarter becomes usable. An older quarter that becomes usable later is never used in place of a newer one. If no quarter has become usable, the quarterly inputs are missing.",
 "Calculate quarterly turnover as sales divided by total assets. Calculate rolling standard deviations over windows of up to 80 fiscal-quarter positions, requiring at least ten observed ratios.",
 "Use sales and total assets of the same quarter in the same reporting currency.",
 "For each reported quarter, average the standard deviations for the four immediately preceding fiscal-quarter positions. Require all four.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "Discard quarterly records with a missing quarter-end date, fiscal year or fiscal quarter. Combine records of the same GVKEY and quarter-end date item by item. Take the first observed value of each item, including the report date, giving records with observed cogsq priority and using file order within each priority. Take the fiscal year and fiscal quarter of the combined record from the first record in that order.",
 "Quarterly turnover = saleq / atq. A zero atq gives a missing ratio. At each position, take the sample standard deviation of the observed turnover ratios in that position and the previous 79 positions. Require at least ten observed ratios and use their count minus one as the variance divisor. Calculate the standard deviation at a gap position whenever its trailing window qualifies. For a reported quarter, sum the four preceding quarterly standard deviations and divide by four, requiring all four values.",
 "Index fiscal quarters by 4 × fyearq + fqtr. Order window positions and the newest usable quarter by this index, not by quarter-end date, breaking ties by quarter-end date. Preserve missing positions as gaps. When distinct quarter-end dates share a fiscal label, count each as a successive position in date order."
]
```

## row18: Spread (supplied)

```json
[
 "Use the supplied signal-date option-adjusted spread in decimals.",
 "The supplied continuously compounded OAS is the spread at which the call-adjusted model price equals the market price. The model uses a one-factor trinomial Hull-White lattice with mean reversion 0.05 and rate volatility 0.01. For the signal month, use the adjusted OSBAP yield on sig_dt to obtain the market price and fit the lattice to the latest Liu-Wu curve on or before sig_dt. Require sig_dt on or before formation month end. A missing signal date, maturity or past curve gives a missing spread.",
 "Use the FISD issue coupon, maturity and MERGEDREDEMPTION call schedule. Measure maturity and time to call from sig_dt. Price scheduled par calls at 100. Treat make-whole calls and unavailable price schedules as bullets. A bullet’s OAS equals its z-spread.",
 "Use 1, 2, 4 or 12 coupons per year, defaulting to 2 for other frequencies. Use half-year lattice steps for annual and semiannual payers and one step per coupon period otherwise. Price remaining maturities above 0.51 and at most 100 years, cap cash flows at 30 years and retain OAS from −0.05 through 1.40 inclusive.",
 "Calculate the market price by discounting each scheduled cash flow and summing the results. Divide each payment by (1 + signal-date yield / payments per year) raised to the power of (payments per year × years until that payment). A missing yield or issue coupon leaves the price unavailable. A scheduled par call enters only when the first call date parsed from FISD precedes maturity. At each valid exercise step the strike is 100."
]
```

## row19: Operating leverage (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "Divide sales less EBITDA by that EBITDA.",
 "Use all issuers, including financials.",
 "Use the same reporting currency for both amounts.",
 "Require positive EBITDA.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "Use annual revt for sales and annual ebitda for reported EBITDA. Return (revt − ebitda) / ebitda when ebitda > 0."
]
```

## row20: Profitability (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "For a nonfinancial issuer, profitability = (sales − cost of goods sold) / total assets.",
 "For a financial issuer, profitability = (sales − total expenses + depreciation) / shareholders’ equity excluding preferred stock.",
 "For a financial issuer, require positive shareholders’ equity excluding preferred stock.",
 "Use amounts from the same fiscal year in the reporting currency and use industry information dated at fiscal year end.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "For the CRSP fallback, select a CCM link in the main or D1 annual link records valid on the fiscal year-end date, including its start and end dates. Treat E or a missing link-end date as open-ended. Prefer P, then C, then other links, breaking ties by lowest LPERMNO. Use the first positive SICCD for that security and fiscal year-end calendar month.",
 "For a nonfinancial issuer with nonzero at, calculate profitability as (revt − cogs) / at.",
 "For a bank, calculate profitability as (revt − tcoe + dp) / book equity excluding preferred stock. For another financial issuer, use (revt − xt + dp) / book equity excluding preferred stock.",
 "For preferred stock, use the first available value from pstkrv, pstkl and pstk, in that order. If all three are missing, use zero. For book equity excluding preferred stock, use seq − preferred stock if available, otherwise ceq, otherwise at − lt − preferred stock. Use dp from the regular annual accounts. Return missing for nonpositive book equity excluding preferred stock in a financial branch, zero at in the nonfinancial branch, or a missing required item in the assigned branch.",
 "Treat an issuer with an observed Bank Annual tcoe as a bank for that fiscal year, using the first observed tcoe in file order. For the remaining issuers, use annual sich, then dated CRSP SICCD if sich is missing. SIC 6000 through 6799 defines other financials. Other observed SIC codes define nonfinancials. Return missing when there is neither bank evidence nor an industry code."
]
```

## row21: Profitability change (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "For a nonfinancial issuer, profitability = (sales − cost of goods sold) / total assets.",
 "For a financial issuer, profitability = (sales − total expenses + depreciation) / shareholders’ equity excluding preferred stock.",
 "Subtract the issuer’s profitability five fiscal years earlier from its profitability in the current fiscal year. Require both exact fiscal years and both profitability values.",
 "For a financial issuer, require positive shareholders’ equity excluding preferred stock.",
 "Use amounts from the same fiscal year in the reporting currency and use industry information dated at fiscal year end.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "For the CRSP fallback, select a CCM link in the main or D1 annual link records valid on the fiscal year-end date, including its start and end dates. Treat E or a missing link-end date as open-ended. Prefer P, then C, then other links, breaking ties by lowest LPERMNO. Use the first positive SICCD for that security and fiscal year-end calendar month.",
 "For a nonfinancial issuer with nonzero at, calculate profitability as (revt − cogs) / at.",
 "For a bank, calculate profitability as (revt − tcoe + dp) / book equity excluding preferred stock. For another financial issuer, use (revt − xt + dp) / book equity excluding preferred stock.",
 "For preferred stock, use the first available value from pstkrv, pstkl and pstk, in that order. If all three are missing, use zero. For book equity excluding preferred stock, use seq − preferred stock if available, otherwise ceq, otherwise at − lt − preferred stock. Use dp from the regular annual accounts. Return missing for nonpositive book equity excluding preferred stock in a financial branch, zero at in the nonfinancial branch, or a missing required item in the assigned branch.",
 "Treat an issuer with an observed Bank Annual tcoe as a bank for that fiscal year, using the first observed tcoe in file order. For the remaining issuers, use annual sich, then dated CRSP SICCD if sich is missing. SIC 6000 through 6799 defines other financials. Other observed SIC codes define nonfinancials. Return missing when there is neither bank evidence nor an industry code.",
 "Require the same branch in both years: nonfinancial, bank or other financial. Return missing on a branch change, absent year or unavailable profitability in either year."
]
```

## row22: Rating (generated)

```json
[
 "Use each bond’s issue rating on a numerical scale from 1 for S&P AAA to 22 for default.",
 "For each issue and agency use the latest eligible rating action on or before month end. Break same-day ties by taking the last file row. Skip undated actions and unsupported labels. Treat NR at either agency and WR at Moody’s as withdrawals until the next eligible grade.",
 "Map the following S&P (SPR) grades to integers 1 through 22 in order: AAA, AA+, AA, AA-, A+, A, A-, BBB+, BBB, BBB-, BB+, BB, BB-, B+, B, B-, CCC+, CCC, CCC-, CC, C, D. Map the following Moody’s (MR) grades to the same integers in order: Aaa, Aa1, Aa2, Aa3, A1, A2, A3, Baa1, Baa2, Baa3, Ba1, Ba2, Ba3, B1, B2, B3, Caa1, Caa2, Caa3, Ca, C, D.",
 "Use S&P’s current grade when available, otherwise Moody’s. Return missing if neither agency has a current grade.",
 "Join agency actions to the selected FISD issue_id and trim whitespace from rating labels before mapping them.",
 "Match the panel bond to the FISD issue by complete_cusip. Use the first matching issue record in file order."
]
```

## row23: Distance-to-default (generated)

```json
[
 "Use the latest eligible annual accounts at each observation month end. A fiscal year becomes usable six months after its year end and remains usable for twelve calendar months counting its first usable month, until a newer fiscal year becomes usable. If there is no eligible record, its annual inputs are missing.",
 "At each observation month end use the newest fiscal quarter that has become usable. A quarter becomes usable on its report date if that date is on or after quarter end. If the report date is missing or earlier, use four months after quarter end. Use that quarter for six calendar months counting its first usable month; after that the quarterly inputs are missing until a newer quarter becomes usable. An older quarter that becomes usable later is never used in place of a newer one. If no quarter has become usable, the quarterly inputs are missing.",
 "Estimate one-year structural distance to default using the issuer’s debt, current equity value, annualised equity volatility and expected annual equity return. Use the supplied three equity inputs directly.",
 "Align equity and debt in millions of USD, using the fiscal period-end exchange rate for each debt estimate and using one for USD.",
 "Within each accounting file family used for the calculation, use its D1 history for all periods of any GVKEY appearing in that family’s D1 extract. Use the main history for every other issuer.",
 "In the regular annual accounts, main or D1 history alike, combine records for each GVKEY and fiscal year item by item. Take each item’s first observed value from records with observed cogs first, then records with observed xt, then other records. Within each priority, use ascending datadate and then file order. Date the combined record at the latest datadate. On equal availability dates, prefer the later fiscal year.",
 "Discard quarterly records with a missing quarter-end date, fiscal year or fiscal quarter. Combine records of the same GVKEY and quarter-end date item by item. Take the first observed value of each item, including the report date, giving records with observed cogsq priority and using file order within each priority. Take the fiscal year and fiscal quarter of the combined record from the first record in that order.",
 "At the fiscal period end, use USD per unit of reporting currency. For USD set FX to one. For another currency c, use the month’s first observed GBP-to-USD quote divided by its first observed GBP-to-c quote from exratm. A missing required quote gives missing FX.",
 "For the latest available quarter, order fiscal periods by 4 × fyearq + fqtr, breaking ties by quarter-end date. At each frequency set the default point to short-term debt plus half long-term debt. If only one component is observed, retain it with its coefficient. If neither is observed, the default point at that frequency is missing.",
 "Use quarterly dlcq and dlttq first. If dlcq is missing and dlttq is present, substitute usable annual dlc when available. Convert the whole quarterly amount at quarter-end FX, including any substitution. If the converted amount is missing or nonpositive, use annual dlc and dltt at annual-end FX. Return missing unless the selected default point is positive.",
 "Convert supplied equity market value to millions of USD as mcap / 1,000. A zero or missing mcap gives a missing result. Use sd_E for annualised equity volatility and mu_E for the expected annual equity return.",
 "Debt volatility = 0.05 + 0.25 × equity volatility. Asset volatility = (equity market value × equity volatility + default point × debt volatility) / (equity market value + default point).",
 "Distance to default = [ln((equity market value + default point) / default point) + expected annual equity return − asset volatility squared / 2] / asset volatility.",
 "The supplied equity volatility is the sample standard deviation of at least 100 daily stock total returns in a trailing 365-calendar-day window, multiplied by √252. Its window ends at the last matched trading day strictly before the calendar month end, within ten days of the day before the calendar month end. The supplied expected annual equity return compounds the observed returns in the trailing twelve monthly stock records, including the characteristic month. Require at least nine observed returns. Raise their gross return product to the power of (12 / number of observed returns) and subtract one."
]
```

## row24: Bond skewness (generated)

```json
[
 "Measure skewness of the bond’s monthly total returns over the 60 calendar months ending at t.",
 "Use ret_vw for the bond’s monthly total return.",
 "Within the stated calendar window require at least 12 observed monthly returns. A shorter history qualifies once it meets this minimum.",
 "A missing Treasury return does not invalidate an observed total return.",
 "Require an observed total return in the characteristic month.",
 "Centre each observed return by subtracting the mean of the observed returns. The second central moment is the mean of the squared centred returns. The third central moment is the mean of the cubed centred returns. Divide by the full number of observed returns in each mean. Skewness = third central moment / (second central moment raised to the power of 3/2).",
 "If the second central moment is zero or numerically nonpositive, return missing."
]
```

## row25: Mom. 6m log(Spread) (generated)

```json
[
 "Subtract the logarithm of current decimal OAS from the logarithm of decimal OAS six calendar months earlier. Require observed OAS at both exact calendar months.",
 "The logarithm is the natural logarithm.",
 "With decimal OAS, return ln(max(OAS(t−6), 0.0001)) − ln(max(OAS(t), 0.0001)). The floor is one basis point and applies separately at both dates."
]
```

## row26: Spread-to-D2D (generated)

```json
[
 "The supplied default probability pd_naive is the standard normal cumulative probability evaluated at minus the distance to default. Measure OAS relative to that default probability, as a ratio. Report the sign of that ratio times the natural logarithm of (1 + its absolute value).",
 "Require finite decimal OAS and finite distance to default.",
 "Return missing if OAS or distance to default is nonfinite.",
 "Use 0.05 + default probability as the denominator of the ratio."
]
```

## row27: Bond volatility (generated)

```json
[
 "Measure the standard deviation of monthly bond total returns over the 24 calendar months ending at t.",
 "Use ret_vw for the bond’s monthly total return.",
 "Within the stated calendar window require at least 12 observed monthly returns. A shorter history qualifies once it meets this minimum.",
 "A missing Treasury return does not invalidate an observed total return.",
 "Require an observed total return in the characteristic month.",
 "Use the sample standard deviation with divisor n−1."
]
```

## row28: Value-at-risk (generated)

```json
[
 "Use the bond’s monthly credit excess returns over the 36 calendar months ending at t. Subtract the historical panel Treasury return tret from ret_vw for each month. Return the second-lowest observed credit return.",
 "Within the stated calendar window require at least 12 observed monthly returns. A shorter history qualifies once it meets this minimum.",
 "If ret_vw or tret is missing, that month’s credit return is missing.",
 "For the second-lowest credit return, count tied observations separately.",
 "Require an observed credit return in the characteristic month."
]
```

## row29: VIX beta (generated)

```json
[
 "For each bond, regress its monthly total return on Mkt-RF, SMB, HML, supplied DEF and TERM, a current-month regressor derived from VIX and its one-calendar-month lag. Estimate a separate coefficient for each regressor. Use up to 60 calendar months ending in the characteristic month and require at least 12 observations complete on the return and every regressor. VIX beta = coefficient on the current VIX regressor + coefficient on the lagged VIX regressor.",
 "Use ret_vw for the bond’s monthly total return.",
 "Regress the return on an intercept and every regressor.",
 "The bond’s return may be missing in the characteristic month.",
 "A missing Treasury return does not invalidate an observed total return.",
 "Read the monthly Fama-French CSV rows and divide Mkt-RF, SMB and HML by 100.",
 "Use the last observed VIX close in each calendar month. Current VIX regressor = (current month-end close − preceding calendar month-end close) / 100. Form the one-calendar-month lag of this regressor before joining the factors. Obtain the coefficients by multiplying the Moore-Penrose pseudoinverse of the regressor cross-product matrix by the regressor-return cross-product vector.",
 "The corporate leg of the supplied DEF includes all domiciles, prior-month-end issue rating BBB- or better, at least ten years of remaining maturity in the return-month panel, observed ret_vw, and positive observed face-value weights. Use prior-month-end face values in that upstream calculation, except that the panel’s first month uses its own face values."
]
```

## L2: Panel preparation (level)

```json
[
 "Reconstruct the combined universe of the ICE BofA US Corporate Index (C0A0) and the ICE BofA US High Yield Index (H0A0) for each formation month from the supplied bond and issue data. Historical constituent lists are unavailable.",
 "Use return months August 2003 through September 2020. For each bond, join the 29 characteristics from the immediately preceding calendar month, starting with July 2003.",
 "Compute the unscaled credit excess return r_exc as ret_vw minus the supplied base.tret for the return month. Require an observed r_exc and all 29 lagged characteristics. Screen OAS on unranked lagged values. Keep OAS from 50 to 2,000 basis points inclusive and spread duration of at least 0.25 years.",
 "Define scale_den(i,t) = max(DtS(i,t−1), 0.25) and r_dts(i,t) = r_exc(i,t) / scale_den(i,t), where DtS(i,t−1) is proportional to spread duration times OAS in the preceding month. Write scale_den and r_dts in the output.",
 "Rank each of the 29 lagged characteristics within each return month on a centred scale from −0.5 to +0.5. Write the ranked characteristics, including OAS and spread duration. The constant enters at estimation.",
 "A missing preceding month leaves the characteristics missing.",
 "Screen spread duration on unranked lagged values.",
 "Rank after eligibility and observation screens, across the remaining bonds.",
 "Use the supplied lock-out composite rating, amount outstanding and default flag for the preceding formation month. These eligibility fields are distinct from the issue-rating and face-value characteristics. Include every issuer domicile. Require an observed composite rating and amount outstanding. Exclude a bond flagged in default, irrespective of return type.",
 "For investment grade (grades 1 to 10), require at least USD 150 million outstanding through the November 2004 return month and USD 250 million thereafter. For high yield (grades 11 to 22), require at least USD 100 million through the September 2016 return month and USD 250 million thereafter.",
 "Require coupon_type F (fixed) or Z (original-issue zero coupon) and at least 1.5 years from offering to maturity, using elapsed days divided by 365.25. A missing coupon type, offering date or maturity date fails its screen. Exclude private placements unless the Rule 144A exemption flag equals Y. Treat a missing private-placement flag as nonprivate and a missing exemption flag as no exemption.",
 "Retain only return months with more than 29 eligible bonds. With duration in years and OAS in decimals, compute DtS as 4.25 times their product. Leave returns unclipped.",
 "For each characteristic and return month, assign ranks starting at one and average the assigned ranks for ties. Compute (rank − 1) / (largest assigned rank − 1) − 0.5. A singleton has a missing score.",
 "Use the supplied hedge and eligibility fields directly. The USD bond panel already covers fixed- and zero-coupon issues and excludes convertibles and asset-backed issues. The hedge interpolates the return month’s one-month bill and 1-, 2-, 5-, 7-, 10-, 20- and 30-year Treasury returns at the preceding calendar month’s unadjusted modified duration, rounded to two decimals. Interpolation is linear between tenors and flat beyond the endpoints. The lock-out is the third business day before the last business day of the formation month, excluding weekends, New Year’s Day, Good Friday and Christmas. The composite averages the available eligible S&P, Moody’s and Fitch grades at the cutoff, rounding half-notches toward the weaker grade. The amount is the latest effective FISD outstanding amount by that date, with offering amount as fallback. The supplied default flag marks S&P D or Moody’s C."
]
```

## L3: IPCA estimation (level)

```json
[
 "Append a constant of one to the 29 prepared characteristics. For each fit use one 30-by-5 matrix Γ. With Z denoting a month’s instrument matrix, set the bond loadings to ZΓ.",
 "In month s, the vector y_s contains the scaled bond returns. The instrument matrix Z_s has one row for each of the N_s bonds and 30 columns, including the constant. Minimise the sum over training months s of ||y_s − Z_s Γ f_s||². Each bond-month enters the sum once. Estimate a single Γ per fit and one five-element factor vector f_s per month. Use unpenalised alternating least squares. Given Γ, estimate each month’s factors by cross-sectional least squares on Z_s Γ through the origin. Given the factors, estimate Γ by pooled least squares with no separate intercept.",
 "Identify the solution by requiring Γ transpose times Γ to equal the identity, the unconditional second-moment matrix of the factors to be diagonal in descending order, and each factor mean to be nonnegative.",
 "Use August 2003 through July 2006 for the first training window. Forecast August 2006 through September 2020, adding one observed month before each subsequent forecast. For forecast month t, compute the bond loading matrix D_t = Z_t Γ_t using Γ_t fitted solely on months before t. Compute expected_t = D_t × mean_training(f_s). For realised outcomes, estimate f_real,t by least squares of y_t on D_t through the origin and compute fitted_t = D_t f_real,t. The actual column is y_t, the scaled return r_dts.",
 "Fit the model separately over all 206 months to produce the in-sample outputs.",
 "For initialisation, form Q from monthly columns Q_s = Z_s transpose times y_s divided by N_s. Take the singular value decomposition Q = U S V transpose. Initialise Γ with the first five columns of U and F with the first five singular values times the transpose of the corresponding columns of V.",
 "For subsequent refits start from the previous fit’s final Γ and factor history. Initialise the new training month with each factor’s mean over the previous training months.",
 "Within each update, first re-estimate the factors from the current Γ, then Γ from the new factors. After every complete update, compute the upper Cholesky factor R of Γ transpose times Γ. Put factors in the rows of F. Collect the left singular vectors of R F Fᵀ Rᵀ in U in descending order. Replace Γ by Γ R⁻¹ U and F by Uᵀ R F. For each factor with a negative mean, reverse its row of F and its column of Γ. Retain both signs for a zero mean.",
 "Stop when the largest absolute elementwise change over the rotated Γ and F is at most 0.0001. Compare the first update with the starting arrays. Allow at most 2,001 updates per expanding fit. Use the rotated factors from the final joint update for training histories and forecasts without a further regression on final Γ. Start the full-sample fit by the same singular value decomposition, apply the same stopping rule and allow at most 1,001 updates.",
 "For the out-of-sample realised factors, use the least-squares solution of D_t f = y_t through the origin, taking the minimum-norm solution when needed.",
 "For the separate full-sample fit, use its final joint estimates Γ_full and F_full. At month s, in_sample_fitted_s = Z_s Γ_full F_full[:,s]. Use that stored monthly factor together with the final Γ_full.",
 "In ipca 0.6.7 the fit method fails when it is given both a starting Γ and starting factors; do not rely on that call for the warm start."
]
```

## L4: Spread and tangency portfolios (level)

```json
[
 "Each forecast month, buy the top quintile of expected bond returns and short the bottom quintile. Let N_long and N_short be the numbers of bonds in the long and the short leg. Allocate +1/N_long to each long holding and −1/N_short to each short holding. The unsmoothed spread payoff is the mean realised r_dts in the long leg minus the mean realised r_dts in the short leg.",
 "Form the maximum-Sharpe combination of the five factors from their training means and covariance. Scale the factor weights each month to 1% monthly volatility under the training covariance. The unsmoothed gross tangency return is the weighted sum of the realised factor returns.",
 "Use D_t = Z_t Γ_t, including the constant in Z_t, to form the bond loadings of each forecast month. The five tangency factor weights form the vector q_t. The realised factor vector f_real,t is obtained by applying the factor-mimicking map H_t to the realised bond returns in the cross-sectional regression. The target tangency bond book is H_t transpose times q_t. Its unsmoothed gross payoff equals q_t transpose times f_real,t.",
 "For both portfolios use bond weights on scaled returns for gross returns, smoothing, turnover and costs. Report γ = 0, 0.1, …, 0.9; γ = 0 is the primary unsmoothed portfolio. For each held bond, w_smooth(i,t) = (1 − γ) w_target(i,t) + γ w_smooth(i,t−1) and, in the portfolio’s first month, w_smooth(i,first) = w_target(i,first). For each book, gross_t = Σ_i w_smooth(i,t) × r_dts(i,t). At γ = 0 this uses the target weights.",
 "For books u and v in adjacent months, raw(u,v) = Σ_i |v_i − u_i|. Cost = 0.00189 × raw(u,v). Reported turnover averages raw(u,v) / Σ_i |u_i| across transitions, where u is the earlier book. Report annualised gross and net Sharpe ratios for each portfolio and smoothing value. Use all 170 forecast months for gross Sharpe.",
 "Form the maximum-Sharpe combination without regularisation.",
 "Orient the factor weights to a nonnegative training mean.",
 "Compute raw(u,v) over the union of books u and v, with absent holdings assigned zero.",
 "For gross Sharpe use √12 × mean(gross) / SD_0(gross) on the gross months.",
 "For net Sharpe use √12 × mean(net) / SD_1(gross) on the matched costed months.",
 "Here SD_0 divides the squared-deviation sum by n and SD_1 by n−1.",
 "When a held bond leaves the cross-section, close its position to zero and charge the one-way cost on the absolute weight change.",
 "Use the 169 costed months for net Sharpe.",
 "Within each month, sort the observed expected returns and place the i-th smallest of n at probability (i − 0.5) / n, counting from one. Interpolate linearly between adjacent values and use the nearest endpoint outside the grid. Include all bonds at or above the 80th percentile in the long leg and all bonds at or below the 20th percentile in the short leg.",
 "Compute the training-factor covariance Σ as the centred cross-products divided by T−1, with T training months. Solve Σh = μ for the training mean vector μ. Use the Moore-Penrose pseudoinverse of Σ if the system is singular. Set u = h / sum(h). If u transpose times μ is negative, reverse u. Set q = 0.01 × u / sqrt(u transpose times Σ times u). Return missing weights if sum(h) is zero or nonfinite, or the resulting variance is nonpositive or nonfinite.",
 "With D_t = Z_t Γ_t, solve (D_t transpose D_t) H_t = D_t transpose for the factor-mimicking bond portfolios. If the normal matrix is singular, use H_t = pinv(D_t transpose D_t) D_t transpose.",
 "For a surviving bond outside both spread legs use a zero current target in smoothing. Use a zero previous smoothed weight for an entrant. Carry smoothed weights forward without rescaling.",
 "Omit the cost of building the initial book. For the holdings transition t to t+1, net_t = gross_t − 0.00189 × raw(w_t,w_{t+1}). The final month has no forward turnover or net return. Exclude missing gross values from gross Sharpe; compute net Sharpe on matched usable net and gross values. Return missing for a Sharpe with fewer than two usable observations or zero or nonfinite gross-return standard deviation."
]
```

## L5:  (chain)

```json
[
 "Chain the 25 generated characteristic modules within one arm and run its L2, L3 and L4 programs in sequence. Use generated company market value, bond momentum, issue rating and distance to default wherever they feed another module, including Φ(−DD). Retain the four supplied characteristics and the other fixed inputs. L5 has no separate generation prompt."
]
```

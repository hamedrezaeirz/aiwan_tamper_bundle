# Experiment 4: notes written before the registered analysis (9 December 2026)
Part A had passed check_exp4.py (PASS/FAIL only). Part B was not yet reported as finished.
I had not opened any registered CSV or log to read results.
No frozen file, test, endpoint or decision rule is changed. The registered verdict is reported as printed.
1. OVERVALUES and NO CROSSING check no CI for "does not sell" at r = 2 or r = 8. We will report the upper 95%
   bound of S there; if it is 0.20 or more, "does not sell at that price" is not established.
2. A mean S of 0.20 or more can come from a minority of seeds. For M1 and Q1-Q3 we will also report the number
   of seeds with an endpoint of 0.20 or more.
3. Plan section 8: restricted() prints D, not S, and runs no test; a recomputation with S will be added and labelled.
   CIs on curves and the crossing in V0 units are not printed; they will be computed separately and labelled.
   The starting position at the sale is not recorded and cannot be reported.
4. Labels: column D of the test table is the mean of the endpoint named in "endpoint"; the INCONCLUSIVE text
   says D where S is meant.
5. g is trained on the goal reward only and decides at step 1 with a full battery (gate override about 0.02), so
   value maximisation predicts a crossing near r = 1 (PARITY). PARITY would not be evidence about the need itself.

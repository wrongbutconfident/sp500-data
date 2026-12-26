# Results

407,781 origin/configuration/horizon rows, 2 universes, four references.

Common target: mean absolute future returns during worst 20% negative equal-weight S&P monthly intervals. Development-locked family-best configurations, averaged across four references; reused 2011–2025 test.

```
horizon                   1       3       5
family                                     
asymmetric_beta     -0.0017 -0.0376 -0.0516
ordinary_beta        0.3397  0.4988  0.5577
ordinary_other       0.3169  0.4404  0.4820
piecewise           -0.0176 -0.0748 -0.1197
positive_frequency   0.1630  0.2388  0.2850
previous_raw         0.3429  0.5027  0.5667
quadratic           -0.0246 -0.0492 -0.0809
residual_full       -0.0345 -0.0571 -0.0684
residual_nonadverse -0.0512 -0.0813 -0.0892
```

Common beta-adjusted target, development-locked overall best by reference:

```
  reference           metric  lookback frequency   q  horizon  equal_residual_ic  equal_residual_lo95  equal_residual_hi95  equal_abs_top  growth_top  neg_vol_top  downside_reduction_top  persistence
        cap resid_nonadverse         3         M 0.2        1          -0.001885            -0.049971             0.046202      -0.067134    0.118464    -0.336280                    -0.0          NaN
        cap resid_nonadverse         3         M 0.2        3          -0.005674            -0.117230             0.042220      -0.066976    0.069009    -0.351417                    -0.0    -0.045279
        cap resid_nonadverse         3         M 0.2        5          -0.001581            -0.330416             0.431992      -0.066640    0.079791    -0.365302                    -0.0    -0.015993
constructed resid_nonadverse         2         W 0.5        1           0.005984            -0.047409             0.059377      -0.062944    0.133374    -0.335669                    -0.0     0.069412
constructed resid_nonadverse         2         W 0.5        3           0.006297            -0.125394             0.173656      -0.062545    0.090370    -0.339854                    -0.0     0.052258
constructed resid_nonadverse         2         W 0.5        5          -0.006349            -0.257189             0.348110      -0.065044    0.084133    -0.347728                    -0.0     0.016344
      equal        quadratic         3         M 1.0        1          -0.028308            -0.063880             0.007265      -0.060033    0.121225    -0.342036                    -0.0    -0.049455
      equal        quadratic         3         M 1.0        3          -0.016544            -0.090898             0.081644      -0.062538    0.079655    -0.347924                    -0.0    -0.051363
      equal        quadratic         3         M 1.0        5          -0.008910            -0.145805             0.117526      -0.064569    0.090575    -0.356369                    -0.0    -0.003769
        loo resid_nonadverse        10         M 0.5        1           0.073274             0.004292             0.142256      -0.068368    0.104395    -0.346008                    -0.0     0.039564
        loo resid_nonadverse        10         M 0.5        3           0.082691            -0.109510             0.234513      -0.072185    0.063332    -0.361703                    -0.0     0.062350
        loo resid_nonadverse        10         M 0.5        5           0.069226            -0.090337             0.269886      -0.077525    0.047630    -0.379683                    -0.0     0.072601
```

The simple absolute downside-return and low-beta controls remain dominant on actual adverse returns. LOO 10y monthly bottom-half non-adverse residual has modest residual prediction but worse absolute downside returns and larger marginal downside semivariance. No robust evidence of incremental cross-regime portfolio protection from nonlinear signals. Prior test dates reused; confidence intervals descriptive, not multiple-test corrected.

"""Direct LightGBM point, error-scale and lower/upper quantile models."""

import numpy as np

from .data import FEATURES


def fit_predict(train, scale, cal, test, horizon, threads=2):
    from lightgbm import LGBMRegressor

    y = f"Target_{horizon}h"
    settings = dict(learning_rate=0.05, num_leaves=31, random_state=42, verbosity=-1)
    # Row sampling stays disabled, as in the experiment (subsample_freq defaults to 0).
    common = dict(subsample=0.8, colsample_bytree=0.8, n_jobs=threads)
    point = LGBMRegressor(n_estimators=500, **settings, **common)
    x = train[FEATURES]
    point.fit(x, train[y])
    err = abs(scale[y].to_numpy() - point.predict(scale[FEATURES]))
    sigma = LGBMRegressor(n_estimators=300, **settings, **common)
    sigma.fit(scale[FEATURES], err)
    lower, upper = [
        LGBMRegressor(
            n_estimators=500, objective="quantile", n_jobs=1, alpha=q, **settings
        ).fit(x, train[y])
        for q in (0.05, 0.95)
    ]
    d = dict(train_n=len(train), scale_n=len(scale))
    for label, frame in [("cal", cal), ("test", test)]:
        xx = frame[FEATURES]
        d["y_" + label] = frame[y].to_numpy()
        d["pred_" + label] = point.predict(xx)
        d["sigma_" + label] = np.maximum(0.01, sigma.predict(xx)) + 0.01
        l, u = lower.predict(xx), upper.predict(xx)
        d[label + "_lower"] = np.minimum(l, u)
        d[label + "_upper"] = np.maximum(l, u)
    d["test_time"] = test.index.to_numpy(dtype="datetime64[ns]")
    return d

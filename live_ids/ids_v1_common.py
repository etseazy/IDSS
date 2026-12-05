"""Shared V1 IDS preprocessing and prediction helpers, matching Clean_v2 notebook."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FlowFeatureCleaner(BaseEstimator, TransformerMixin):
    def __init__(self, feature_schema):
        self.feature_schema = list(feature_schema)

    def _matrix(self, X):
        if isinstance(X, dict):
            X = pd.DataFrame([X])
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=self.feature_schema)
        missing = [c for c in self.feature_schema if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        return X[self.feature_schema].apply(
            pd.to_numeric, errors="coerce"
        ).to_numpy(dtype=np.float32)

    def fit(self, X, y=None):
        M = self._matrix(X)
        finite = np.where(np.isfinite(M), M, np.nan)
        with np.errstate(all="ignore"):
            self.median_ = np.nanmedian(finite, axis=0)
            self.max_ = np.nanmax(finite, axis=0)
            self.min_ = np.nanmin(finite, axis=0)
        self.median_ = np.nan_to_num(self.median_, nan=0.0).astype(np.float32)
        self.max_ = np.nan_to_num(self.max_, nan=0.0).astype(np.float32)
        self.min_ = np.nan_to_num(self.min_, nan=0.0).astype(np.float32)
        self.n_features_in_ = len(self.feature_schema)
        return self

    def transform(self, X):
        M = self._matrix(X)
        M = np.where(np.isposinf(M), self.max_, M)
        M = np.where(np.isneginf(M), self.min_, M)
        M = np.where(np.isnan(M), self.median_, M)
        return np.ascontiguousarray(M, dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_schema, dtype=object)


def predict_flow(flow_dataframe, pipeline, threshold=0.5, feature_schema=None):
    if isinstance(flow_dataframe, dict):
        flow_dataframe = pd.DataFrame([flow_dataframe])
    if feature_schema is None:
        feature_schema = pipeline.named_steps["cleaner"].feature_schema
    X = flow_dataframe[list(feature_schema)]
    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(np.int8)
    return pd.DataFrame(
        {
            "attack_probability": proba,
            "prediction": pred,
            "label": np.where(pred == 1, "ATTACK", "BENIGN"),
            "confidence": np.where(pred == 1, proba, 1.0 - proba),
        },
        index=flow_dataframe.index,
    )

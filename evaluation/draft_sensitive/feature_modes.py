import pandas as pd


FEATURE_BOTH = "Both"
FEATURE_DATA_SIZE_ONLY = "Data Size Only"
FEATURE_TIME_ONLY = "Time Only"


def _zeros_like(values, numeric_type):
    return [numeric_type(0) for _ in values]


def apply_feature_mode(df: pd.DataFrame, feature_mode: str) -> pd.DataFrame:
    if "time_diffs" not in df.columns or "data_lengths" not in df.columns:
        raise ValueError("df must contain time_diffs and data_lengths columns")

    result = df.copy(deep=True)
    result["time_diffs"] = result["time_diffs"].apply(list)
    result["data_lengths"] = result["data_lengths"].apply(list)

    if feature_mode == FEATURE_BOTH:
        return result
    if feature_mode == FEATURE_DATA_SIZE_ONLY:
        result["time_diffs"] = result["time_diffs"].apply(lambda values: _zeros_like(values, float))
        return result
    if feature_mode == FEATURE_TIME_ONLY:
        result["data_lengths"] = result["data_lengths"].apply(lambda values: _zeros_like(values, int))
        return result

    raise ValueError(f"unsupported feature mode: {feature_mode}")

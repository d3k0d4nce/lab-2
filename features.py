import numpy as np
import pandas as pd


def mad(values):
    """Медианное абсолютное отклонение с нормировочным коэффициентом."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 1e-9
    center = np.median(values)
    return max(float(1.4826 * np.median(np.abs(values - center))), 1e-9)


class FeatureContext:
    def __init__(self, period, short, global_scale, seasonal_days=7):
        self.period = int(period)
        self.short = int(short)
        self.global_scale = float(global_scale)
        self.seasonal_days = int(seasonal_days)


def fit_context(series, step_seconds, train_mask, seasonal_days=7):
    """Оценивает масштаб только по обучающим нормальным наблюдениям."""
    values = np.asarray(series, dtype=float)
    mask = np.asarray(train_mask, dtype=bool)

    train_values = values[:len(mask)][mask]
    train_values = train_values[np.isfinite(train_values)]
    if len(train_values) == 0:
        raise ValueError("Нет нормальных наблюдений для настройки признаков.")

    period = max(1, int(round(86400 / step_seconds)))
    short = max(12, period // 24)

    return FeatureContext(
        period=period,
        short=short,
        global_scale=mad(train_values),
        seasonal_days=seasonal_days,
    )


def seasonal_component(series, context):
    """База и масштаб по предыдущим значениям того же временного слота."""
    values = series.to_numpy(dtype=float)
    n = len(values)
    period = context.period
    days = context.seasonal_days

    baseline = np.full(n, np.nan)
    scale = np.full(n, np.nan)

    for i in range(days * period, n):
        history = [
            values[i - day * period]
            for day in range(1, days + 1)
            if i - day * period >= 0
        ]
        history = np.asarray(history, dtype=float)
        history = history[np.isfinite(history)]

        if len(history) < max(3, days // 2):
            continue

        center = np.median(history)
        baseline[i] = center
        scale[i] = max(
            1.4826 * np.median(np.abs(history - center)),
            0.3 * context.global_scale,
        )

    z = (values - baseline) / scale
    return (
        pd.Series(z, index=series.index).replace(
            [np.inf, -np.inf], np.nan
        ).fillna(0.0),
        pd.Series(baseline, index=series.index),
        pd.Series(scale, index=series.index),
    )


def build_features(series, context):
    """Строит два признака, используемые итоговым детектором."""
    series = pd.Series(
        np.asarray(series, dtype=float),
        index=getattr(series, "index", None),
    )

    z_seas, seasonal_base, seasonal_scale = seasonal_component(
        series, context
    )

    window = context.period
    min_periods = max(5, window // 4)

    rolling_median = series.rolling(
        window=window,
        min_periods=min_periods,
    ).median().shift(1)

    rolling_deviation = (
        (series - rolling_median).abs()
        .rolling(window=window, min_periods=min_periods)
        .median()
        .shift(1)
    )

    level_scale = np.maximum(
        1.4826 * rolling_deviation,
        0.75 * context.global_scale,
    )

    z_level = (
        (rolling_median - seasonal_base)
        / np.maximum(level_scale, seasonal_scale)
    )

    result = pd.DataFrame({
        "z_seas": z_seas,
        "z_level": z_level,
    }, index=series.index)

    return result.replace([np.inf, -np.inf], np.nan).fillna(0.0)

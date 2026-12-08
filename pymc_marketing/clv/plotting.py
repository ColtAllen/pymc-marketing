#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Plotting functions for the CLV module."""

import warnings
from collections.abc import Sequence
from typing import Literal

import arviz as az
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import pymc as pm
import seaborn as sns
import xarray
from arviz_stats.ecdf_utils import (
    compute_ecdf,
    get_pointwise_confidence_band,
    simulate_confidence_bands,
)
from matplotlib.lines import Line2D
from narwhals.stable.v2.typing import IntoFrame

from pymc_marketing.clv import BetaGeoModel, ParetoNBDModel
from pymc_marketing.clv._narwhals_utils import (
    TIME_UNIT_DAYS,
    TempCol,
    TimeSpec,
    _collect_small,
    _prepare_transactions,
    _resolve_time_spec,
)
from pymc_marketing.names.clv import Col, Dim, Var

__all__ = [
    "plot_cohorts",
    "plot_customer_exposure",
    "plot_expected_purchases_over_time",
    "plot_expected_purchases_ppc",
    "plot_frequency_recency_matrix",
    "plot_probability_alive_matrix",
]

# Predictive samples per observation below which the ECDF confidence band is too narrow, because
# the reference CDF is estimated rather than known. Simulated coverage of a nominal 95% band, on
# negative-binomial counts with n = 2357: 0.28-0.41 at a ratio of 1, 0.83 at 10, 0.89 at 20, and
# indistinguishable from nominal (0.90-0.96, within Monte Carlo error at these replicate counts)
# from 50 upwards.
_MIN_PPC_RATIO = 20

# Predictive draws per customer used to estimate the ECDF reference CDF on a point-estimate fit,
# whose posterior holds a single draw. Bounded rather than taken from `samples`, because the cost is
# linear in the draws while the coverage above saturates well before this: at 20k customers a ratio
# of 1000 costs 646 MB and 171 s, against 38 MB and 9 s at 50, for no measurable gain.
_REFERENCE_DRAWS = 100

# Cell count above which per-cell annotations on a cohort heatmap become unreadable, so they
# are suppressed unless the caller asks for them explicitly. A daily transaction log easily
# produces hundreds of cohorts by hundreds of periods.
_MAX_ANNOT_CELLS = 200


def plot_customer_exposure(
    df: pd.DataFrame,
    linewidth: float | None = None,
    size: float | None = None,
    labels: Sequence[str] | None = None,
    colors: Sequence[str] | None = None,
    padding: float = 0.25,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot the recency and T of DataFrame of customers.

    Plots customers as horizontal lines with markers representing their recency and T starting.
    Order is the same as the DataFrame and plotted from the bottom up.

    The lines are colored by recency and T.

    Parameters
    ----------
    df : pd.DataFrame
        A DataFrame with columns "recency" and "T" representing the recency and age of customers.
    linewidth : float, optional
        The width of the horizontal lines in the plot.
    size : float, optional
        The size of the markers in the plot.
    labels : Sequence[str], optional
        A sequence of labels for the legend. Default is ["Recency", "T"].
    colors : Sequence[str], optional
        A sequence of colors for the legend. Default is ["C0", "C1"].
    padding : float, optional
        The padding around the plot. Default is 0.25.
    ax : plt.Axes, optional
        A matplotlib axes instance to plot on. If None, a new figure and axes is created.

    Returns
    -------
    plt.Axes
        The matplotlib axes instance.

    Examples
    --------
    Plot customer exposure

    .. code-block:: python

        df = pd.DataFrame({"recency": [0, 1, 2, 3, 4], "T": [5, 5, 5, 5, 5]})

        plot_customer_exposure(df)

    Plot customer exposure ordered by recency and T

    .. code-block:: python

        (df.sort_values(["recency", "T"]).pipe(plot_customer_exposure))

    Plot exposure for only those with time until last purchase is less than 3

    .. code-block:: python

        (df.query("T - recency < 3").pipe(plot_customer_exposure))

    """
    if padding < 0:
        raise ValueError("padding must be non-negative")

    if size is not None and size < 0:
        raise ValueError("size must be non-negative")

    if linewidth is not None and linewidth < 0:
        raise ValueError("linewidth must be non-negative")

    if ax is None:
        ax = plt.gca()

    n = len(df)
    customer_idx = np.arange(1, n + 1)

    recency = df[Col.RECENCY].to_numpy()
    T = df[Col.T].to_numpy()

    if colors is None:
        colors = ["C0", "C1"]

    if len(colors) != 2:
        raise ValueError("colors must be a sequence of length 2")

    recency_color, T_color = colors

    ax.hlines(
        y=customer_idx, xmin=0, xmax=recency, linewidth=linewidth, color=recency_color
    )
    ax.hlines(y=customer_idx, xmin=recency, xmax=T, linewidth=linewidth, color=T_color)

    ax.scatter(x=recency, y=customer_idx, linewidth=linewidth, s=size, c=recency_color)
    ax.scatter(x=T, y=customer_idx, linewidth=linewidth, s=size, c=T_color)

    ax.set(
        xlabel="Time since first purchase",
        ylabel="Customer",
        xlim=(0 - padding, T.max() + padding),
        ylim=(1 - padding, n + padding),
        title="Customer Exposure",
    )

    if labels is None:
        labels = ["Recency", "T"]

    if len(labels) != 2:
        raise ValueError("labels must be a sequence of length 2")

    recency_label, T_label = labels

    legend_elements = [
        Line2D([0], [0], color=recency_color, label=recency_label),
        Line2D([0], [0], color=T_color, label=T_label),
    ]

    ax.legend(handles=legend_elements, loc="best")

    return ax


def _cohorts_from_transactions(
    data: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    spec: TimeSpec,
) -> pd.DataFrame:
    """Derive cohort labels and activity ages from a transaction log.

    A customer's cohort is the period of their first transaction, and their *age of last
    activity* is the number of periods between that and their final transaction. Column
    ``n`` counts the customers sharing each pair of first and last periods.
    """
    frame, _ = _prepare_transactions(data, customer_id_col, datetime_col, None, spec)
    # One row per (first, last) period pair rather than per customer, so the collected
    # frame stays small however many customers there are.
    spans = _collect_small(
        frame.group_by(customer_id_col)
        .agg(
            nw.col(TempCol.PERIOD).min().alias(TempCol.FIRST),
            nw.col(TempCol.PERIOD).max().alias(TempCol.LAST),
        )
        .group_by(TempCol.FIRST, TempCol.LAST)
        .agg(nw.len().alias("n"))
    )
    first = spans[TempCol.FIRST].to_numpy()
    last = spans[TempCol.LAST].to_numpy()
    observation_end = last.max()
    period_days = TIME_UNIT_DAYS[spec.unit]

    def periods_between(start, stop) -> np.ndarray:
        # Starts of n calendar periods are within a few days of n mean period lengths.
        return np.rint((stop - start) / period_days).astype(np.int64)

    return pd.DataFrame(
        {
            Col.COHORT: pd.PeriodIndex(
                pd.to_datetime(first, unit="D"), freq=_period_freq(spec)
            ),
            "age_last": periods_between(first, last),
            "n_ages": periods_between(first, observation_end),
            "n": spans["n"].to_numpy(),
        }
    )


def _cohorts_from_summary(data: IntoFrame, cohort_col: str | None) -> pd.DataFrame:
    """Derive customer-level cohort labels and activity ages from a summary DataFrame.

    *recency* is taken as the age of last activity. Each row is one customer. When no cohort column is available the
    acquisition cohort is recovered from *T*: a larger *T* means an earlier acquisition.
    """
    data = nw.from_native(data, eager_only=True)
    missing = [col for col in (Col.RECENCY, Col.T) if col not in data.columns]
    if missing:
        raise ValueError(
            f"Summary data must contain 'recency' and 'T' columns; missing {missing}. "
            "Pass 'datetime_col' to supply a raw transaction log instead."
        )

    if cohort_col is None and Col.COHORT in data.columns:
        cohort_col = Col.COHORT

    if cohort_col is not None:
        if cohort_col not in data.columns:
            raise ValueError(f"'{cohort_col}' is not a column of the provided data.")
        labels = data[cohort_col].to_numpy()
    else:
        T = data[Col.T].to_numpy().astype(float)
        labels = np.rint(T.max() - T).astype(np.int64)
        if len(np.unique(labels)) == 1:
            warnings.warn(
                "All customers share the same 'T', so they collapse into a single cohort. "
                "Supply 'cohort_col' to group customers explicitly.",
                UserWarning,
                stacklevel=3,
            )

    return pd.DataFrame(
        {
            Col.COHORT: labels,
            "age_last": data[Col.RECENCY].to_numpy(),
            "n_ages": data[Col.T].to_numpy(),
            "n": 1,
        }
    )


def _cohort_retention_table(customers: pd.DataFrame, show_pct: bool) -> pd.DataFrame:
    """Count customers still active at each cohort age, one row per cohort and age.

    Each row of *customers* stands for ``n`` customers.
    """
    frames = []

    for label, group in customers.groupby(Col.COHORT, sort=True):
        n_ages = int(np.floor(group["n_ages"].max()))
        if n_ages < 1:
            continue
        ages = np.arange(n_ages)
        # A customer is retained at age ``a`` when their last observed activity falls
        # strictly after it, which makes the resulting curve non-increasing in age.
        n = group["n"].to_numpy()
        surviving = n @ (group["age_last"].to_numpy()[:, None] > ages[None, :])
        value = 100 * surviving / n.sum() if show_pct else surviving
        frames.append(
            pd.DataFrame({Col.COHORT: label, "cohort_age": ages, "value": value})
        )

    if not frames:
        raise ValueError(
            "No cohort has a full period of follow-up, so there is nothing to plot."
        )

    return pd.concat(frames, ignore_index=True)


def _cohort_periods(labels: pd.Series, spec: TimeSpec) -> dict | None:
    """Map cohort labels onto periods, or return ``None`` when they are not dates."""
    unique = pd.Index(pd.unique(labels))

    if isinstance(unique, pd.PeriodIndex):
        return {label: label for label in unique}
    if unique.dtype.kind in "iuf":
        return None

    try:
        with warnings.catch_warnings():
            # Mixed or unusual label formats warn about falling back to dateutil; the
            # except branch below already handles labels that are not dates at all.
            warnings.simplefilter("ignore", UserWarning)
            periods = pd.to_datetime(unique).to_period(_period_freq(spec))
    except (ValueError, TypeError):
        return None

    return dict(zip(unique, periods, strict=True))


def _warn_on_cohort_spacing(period_map: dict) -> None:
    """Warn when *time_unit* is finer than the spacing between consecutive cohorts."""
    periods = pd.PeriodIndex(sorted(set(period_map.values())))
    if len(periods) < 2:
        return

    step = np.diff(np.asarray(periods.astype("int64"))).min()
    if step > 1:
        warnings.warn(
            f"Consecutive cohorts are {step} '{periods.freqstr}' periods apart. 'time_unit' "
            "likely does not match the cohort spacing, which will stretch the calendar axis.",
            UserWarning,
            stacklevel=3,
        )


def plot_cohorts(
    data: IntoFrame,
    *,
    cohort_col: str | None = None,
    customer_id_col: str = Col.CUSTOMER_ID,
    datetime_col: str | None = None,
    time_unit: str = "day",
    week_start: str | None = None,
    show_pct: bool = False,
    x_axis: Literal["auto", "calendar", "cohort_age"] = "auto",
    annot: bool | None = None,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str = "Cohort",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot observed cohort retention as a heatmap.

    Each row is a cohort and each column a point in time, with cells reporting how many of
    that cohort were still active. This is a description of the observed data only; no model
    is fitted or consulted, so it accepts the data shapes used by every CLV transaction
    model.

    Data can be supplied in either of two forms:

    * a **summary DataFrame** with *recency* and *T*, as consumed by ``BetaGeoModel``,
      ``ModifiedBetaGeoModel``, ``ParetoNBDModel``, ``BetaGeoBetaBinomModel`` and
      ``ShiftedBetaGeoModel``;
    * a **raw transaction log**, by passing *datetime_col*.

    A customer counts as retained at cohort age ``a`` when their last observed activity falls
    strictly after ``a``. Note what this means for the first column, because it differs by
    model family. ``ShiftedBetaGeoModel`` records *recency* as the one-indexed period of the
    last contract renewal, so *recency* is always at least 1 and age 0 is 100% by
    construction. In RFM data *recency* is elapsed time since the first purchase, which is 0
    for one-time buyers, so age 0 sits below 100% and reads as the repeat-purchase rate.
    Percentages are always relative to the full cohort size.

    Parameters
    ----------
    data : DataFrame
        Any eager dataframe supported by Narwhals holding *recency* and *T*, or a raw
        transaction log in any dataframe supported by Narwhals holding *customer_id_col*
        and *datetime_col*, which must have a datetime or date dtype.
    cohort_col : str, optional
        Column holding the cohort label. Defaults to ``"cohort"`` when that column is
        present. If neither is available the acquisition cohort is derived from *T*, since a
        larger *T* implies an earlier acquisition. Ignored when *datetime_col* is given.
    customer_id_col : str, optional
        Column denoting the customer ID. Only used for a transaction log. Default:
        ``"customer_id"``.
    datetime_col : str, optional
        Column denoting the transaction datetimes. Supplying it switches *data* from summary
        to transaction-log interpretation.
    time_unit : {"day", "week", "month", "quarter", "year"}, optional
        Length of one time period, both for bucketing a transaction log into calendar
        periods and for advancing the calendar axis. Default: ``"day"``.
    week_start : str, optional
        First day of the week for weekly periods, e.g. ``"sunday"``. Default
        ``"monday"``.
    show_pct : bool, optional
        Default: *False*. Show retention as a percentage of the cohort's starting size rather
        than as raw customer counts.
    x_axis : str, optional
        ``'calendar'`` places cohorts on a shared absolute timeline, giving the familiar
        upper-triangular chart. ``'cohort_age'`` indexes columns by periods since the cohort
        started, giving a rectangular chart, and is the only option when cohort labels are
        not dates. Default: ``'auto'``, which uses ``'calendar'`` where the labels permit it.
    annot : bool, optional
        Write the value into each cell. Defaults to *True* for small matrices and *False*
        beyond 200 cells, where the annotations stop being readable.
    title : str, optional
        Figure title
    xlabel : str, optional
        Figure xlabel
    ylabel : str, optional
        Figure ylabel
    ax : matplotlib.Axes, optional
        A matplotlib Axes instance. Creates new axes instance by default.
    kwargs
        Passed into the seaborn.heatmap command.

    Returns
    -------
    axes : matplotlib.AxesSubplot

    Raises
    ------
    ValueError
        If *x_axis* is not a recognized option, if ``'calendar'`` is requested for cohort
        labels that are not dates, if a summary DataFrame lacks *recency* or *T*, or if no
        cohort has a full period of follow-up.

    Examples
    --------
    Retention percentages from a summary DataFrame:

    .. code-block:: python

        from pymc_marketing.clv import plot_cohorts

        plot_cohorts(rfm_data, show_pct=True)

    A monthly cohort chart built straight from a transaction log:

    .. code-block:: python

        plot_cohorts(
            transactions,
            customer_id_col="id",
            datetime_col="date",
            time_unit="month",
        )

    """
    if x_axis not in ("auto", "calendar", "cohort_age"):
        raise ValueError("'x_axis' must be one of 'auto', 'calendar' or 'cohort_age'.")

    spec = _resolve_time_spec(None, time_unit, week_start)

    if datetime_col is not None:
        customers = _cohorts_from_transactions(
            data, customer_id_col, datetime_col, spec
        )
    else:
        customers = _cohorts_from_summary(data, cohort_col)

    table = _cohort_retention_table(customers, show_pct)
    period_map = _cohort_periods(table[Col.COHORT], spec)

    if period_map is None:
        if x_axis == "calendar":
            raise ValueError(
                "Cohort labels could not be interpreted as dates, so 'calendar' is not "
                "available for 'x_axis'. Use 'cohort_age' instead."
            )
        use_calendar = False
    else:
        use_calendar = x_axis != "cohort_age"

    if period_map is not None and use_calendar:
        starts = table[Col.COHORT].map(period_map)
        columns = pd.PeriodIndex(
            [
                start + age
                for start, age in zip(starts, table["cohort_age"], strict=True)
            ]
        )
        table = table.assign(column=columns.astype(str))
        _warn_on_cohort_spacing(period_map)
    else:
        table = table.assign(column=table["cohort_age"])

    pivot = table.pivot(index=Col.COHORT, columns="column", values="value")
    pivot = pivot.sort_index()[sorted(pivot.columns)]

    if annot is None:
        annot = pivot.size <= _MAX_ANNOT_CELLS

    if ax is None:
        ax = plt.subplot(111)

    if show_pct:
        fmt = ".0f"
        cbar_format = mtick.FuncFormatter(lambda y, _: f"{y:.0f}%")
        default_title = "Cohort Retention Rate (%)"
    else:
        fmt = ",.0f"
        cbar_format = mtick.FuncFormatter(lambda y, _: f"{y:,.0f}")
        default_title = "Cohort Customer Counts"

    kwargs.setdefault("cmap", "viridis_r")
    kwargs.setdefault("linewidths", 0.2)
    kwargs.setdefault("linecolor", "black")
    kwargs.setdefault("cbar_kws", {"format": cbar_format})

    sns.heatmap(pivot, annot=annot, fmt=fmt, ax=ax, **kwargs)

    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    ax.set(
        title=default_title if title is None else title,
        xlabel=("Time Period" if use_calendar else "Cohort Age")
        if xlabel is None
        else xlabel,
        ylabel=ylabel,
    )

    return ax


def _create_frequency_recency_meshes(
    max_frequency: int,
    max_recency: int,
) -> tuple[np.ndarray, np.ndarray]:
    frequency = np.arange(max_frequency + 1)
    recency = np.arange(max_recency + 1)
    mesh_frequency, mesh_recency = np.meshgrid(frequency, recency)

    return mesh_frequency, mesh_recency


def plot_frequency_recency_matrix(
    model: BetaGeoModel | ParetoNBDModel,
    future_t: int = 1,
    max_frequency: int | None = None,
    max_recency: int | None = None,
    title: str | None = None,
    xlabel: str = "Customer's Historical Frequency",
    ylabel: str = "Customer's Recency",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot expected purchases in *future_t* time periods as a heatmap based on customer population *frequency* and *recency*.

    Parameters
    ----------
    model: CLV model
        A fitted CLV model.
    future_t: float, optional
        Future time periods over which to run predictions.
    max_frequency: int, optional
        The maximum *frequency* to plot. Defaults to max observed *frequency*.
    max_recency: int, optional
        The maximum *recency* to plot. This also determines the age of the customer. Defaults to max observed *recency*.
    title: str, optional
        Figure title
    xlabel: str, optional
        Figure xlabel
    ylabel: str, optional
        Figure ylabel
    ax: plt.Axes, optional
        A matplotlib axes instance. Creates new axes instance by default.
    kwargs
        Passed into the matplotlib.imshow command.

    Returns
    -------
    axes: matplotlib.AxesSubplot

    """  # noqa: E501
    if max_frequency is None:
        max_frequency = int(model.data[Col.FREQUENCY].max())

    if max_recency is None:
        max_recency = int(model.data[Col.RECENCY].max())

    mesh_frequency, mesh_recency = _create_frequency_recency_meshes(
        max_frequency=max_frequency,
        max_recency=max_recency,
    )

    # create dataframe for model input
    transaction_data = pd.DataFrame(
        {
            Col.CUSTOMER_ID: np.arange(mesh_recency.size),  # placeholder
            Col.FREQUENCY: mesh_frequency.ravel(),
            Col.RECENCY: mesh_recency.ravel(),
            Col.T: max_recency,
        }
    )

    # run model predictions to create heatmap values
    Z = (
        model.expected_purchases(
            data=transaction_data,
            future_t=future_t,
        )
        .mean(("draw", "chain"))
        .values.reshape(mesh_recency.shape)
    )

    if ax is None:
        ax = plt.subplot(111)

    pcm = ax.imshow(Z, **kwargs)
    if title is None:
        title = (
            "Expected Number of Future Purchases for {} Unit{} of Time,".format(
                future_t, "s"[future_t == 1 :]
            )
            + "\nby Frequency and Recency of a Customer"
        )

    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
    )

    _force_aspect(ax)

    # plot colorbar beside matrix
    plt.colorbar(pcm, ax=ax)

    return ax


def plot_probability_alive_matrix(
    model: BetaGeoModel | ParetoNBDModel,
    max_frequency: int | None = None,
    max_recency: int | None = None,
    title: str = "Probability Customer is Alive,\nby Frequency and Recency of a Customer",
    xlabel: str = "Customer's Historical Frequency",
    ylabel: str = "Customer's Recency",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot probability alive matrix as a heatmap based on customer population *frequency* and *recency*.

    Parameters
    ----------
    model: CLV model
        A fitted CLV model.
    max_frequency: int, optional
        The maximum *frequency* to plot. Defaults to max observed *frequency*.
    max_recency: int, optional
        The maximum *recency* to plot. This also determines the age of the customer. Defaults to max observed *recency*.
    title: str, optional
        Figure title
    xlabel: str, optional
        Figure xlabel
    ylabel: str, optional
        Figure ylabel
    ax: plt.Axes, optional
        A matplotlib axes instance. Creates new axes instance by default.
    kwargs
        Passed into the matplotlib.imshow command.

    Returns
    -------
    axes: matplotlib.AxesSubplot

    """
    if max_frequency is None:
        max_frequency = int(model.data[Col.FREQUENCY].max())

    if max_recency is None:
        max_recency = int(model.data[Col.RECENCY].max())

    mesh_frequency, mesh_recency = _create_frequency_recency_meshes(
        max_frequency=max_frequency,
        max_recency=max_recency,
    )

    # create dataframe for model input
    transaction_data = pd.DataFrame(
        {
            Col.CUSTOMER_ID: np.arange(mesh_recency.size),  # placeholder
            Col.FREQUENCY: mesh_frequency.ravel(),
            Col.RECENCY: mesh_recency.ravel(),
            Col.T: max_recency,
        }
    )

    # run model predictions to create heatmap values
    Z = (
        model.expected_probability_alive(data=transaction_data)
        .mean(("draw", "chain"))
        .values.reshape(mesh_recency.shape)
    )

    interpolation = kwargs.pop("interpolation", "none")

    if ax is None:
        ax = plt.subplot(111)

    pcm = ax.imshow(Z, interpolation=interpolation, **kwargs)

    ax.set(
        xlabel=xlabel,
        ylabel=ylabel,
        title=title,
    )
    _force_aspect(ax)

    # plot colorbar beside matrix
    plt.colorbar(pcm, ax=ax)

    return ax


# pandas period alias of each time unit, for the optional date index.
_PERIOD_ALIASES = {"day": "D", "month": "M", "quarter": "Q", "year": "Y"}
# pandas names a week by its last day, the day before ``week_start``.
_WEEK_ENDS = ("SUN", "MON", "TUE", "WED", "THU", "FRI", "SAT")


def _period_freq(spec: TimeSpec) -> str:
    """Pandas period frequency of ``spec.unit``, weeks starting on ``week_start``."""
    if spec.unit == "week":
        return f"W-{_WEEK_ENDS[spec.week_start_offset]}"
    return _PERIOD_ALIASES[spec.unit]


def _cumulative_transactions_posterior(
    model: BetaGeoModel | ParetoNBDModel,
    transactions: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    t: int,
    granularity: str | None = None,
    time_unit: str = "day",
    week_start: str | None = None,
    set_index_date: bool = False,
) -> tuple[np.ndarray, xarray.DataArray, pd.Index | range]:
    """
    Aggregate actual and expected cumulative transactions over time for a fitted ``BetaGeoModel`` or ``ParetoNBDModel``.

    This function follows the formulation on page 8 of [1]_. Specifically, we take only customers who have made their
    first transaction before the specified number of ``t`` time periods, run ``expected_purchases_new_customer()``
    for all remaining time periods, then sum across the customer population.

    Adapted from legacy ``lifetimes`` library:
    https://github.com/CamDavidsonPilon/lifetimes/blob/master/lifetimes/utils.py#L506

    Parameters
    ----------
    model:
        A fitted ``BetaGeoModel`` or ``ParetoNBDModel``.
    transactions : DataFrame
        Any dataframe supported by Narwhals, containing *customer_id_col* and
        *datetime_col*, which must have a datetime or date dtype.
    customer_id_col : string
        Column in the *transactions* DataFrame denoting the *customer_id*.
    datetime_col :  string
        Column in the *transactions* DataFrame denoting datetimes purchase were made.
    t: int
        Number of periods of ``granularity`` since the earliest transaction for which
        we want to aggregate cumulative transactions.
    granularity : string, optional
        Calendar period in which a customer's purchases count as one transaction:
        ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or ``"year"``. Defaults to the period
        of ``time_unit``.
    time_unit : {"day", "week", "month", "quarter", "year"}, optional
        Unit the model was fitted in. Default ``"day"``. It must be the period of
        ``granularity`` or a whole number of them, as with daily periods and a
        model in weeks; the result then has one row per ``time_unit``.
    week_start : string, optional
        First day of the week for weekly periods, e.g. ``"sunday"``. Default
        ``"monday"``.
    set_index_date: bool, optional
        Set to True to return a dataframe with a period index.

    Returns
    -------
    actual : numpy.ndarray
        Observed cumulative repeat transactions, one value per ``time_unit``.
    predicted : xarray.DataArray
        Expected cumulative repeat transactions with dims ``("chain", "draw",
        "period")``, so callers can summarise the posterior. Its mean over
        ``chain`` and ``draw`` is the convolution of the posterior mean curve,
        since the convolution is linear.
    index : pandas.PeriodIndex or range
        Label of each ``period``: period numbers, or calendar periods when
        *set_index_date* is True.

    References
    ----------
    .. [1] Fader, Peter S., Bruce G.S. Hardie, and Ka Lok Lee (2005),
    A Note on Implementing the Pareto/NBD Model in MATLAB.
    http://brucehardie.com/notes/008/
    """
    spec = _resolve_time_spec(granularity, time_unit, week_start)
    period_days = TIME_UNIT_DAYS[spec.unit]
    step = TIME_UNIT_DAYS[spec.time_unit] / period_days
    if not step.is_integer():
        raise ValueError(
            f"time_unit {time_unit!r} is not a whole number of {spec.unit}s; use the "
            "unit of the granularity or a multiple of it."
        )
    step = int(step)

    frame, _ = _prepare_transactions(
        transactions, customer_id_col, datetime_col, None, spec
    )
    # Two small tables, one row per period: the customers who buy in it, and those
    # among them who buy for the first time.
    active = _collect_small(
        frame.group_by(TempCol.PERIOD).agg(
            nw.col(customer_id_col).n_unique().alias("n")
        )
    )
    first = _collect_small(
        frame.group_by(customer_id_col)
        .agg(nw.col(TempCol.PERIOD).min())
        .group_by(TempCol.PERIOD)
        .agg(nw.len().alias("n"))
    )
    start = int(first[TempCol.PERIOD].min())

    def per_period(counts: nw.DataFrame) -> np.ndarray:
        """Return the counts of periods 0 to ``t`` after the log's first purchase."""
        days = counts[TempCol.PERIOD].to_numpy() - start
        # Whole periods: starts of n calendar periods are within a few days of n
        # times the mean period length.
        index = np.rint(days / period_days).astype(int)
        result = np.zeros(t + 1)
        result[index[index <= t]] = counts["n"].to_numpy()[index <= t]
        return result

    new_customers = per_period(first)
    repeat_purchases = per_period(active) - new_customers

    # Expected purchases of one new customer after 1 to ``t`` periods, in the
    # model's unit. The id column only labels the rows.
    # TODO: This does not currently support a covariate model
    horizons = np.arange(1, t + 1) / step
    expected = model.expected_purchases_new_customer(
        pd.DataFrame({Col.CUSTOMER_ID: horizons, Col.NEW_CUSTOMER_T: horizons})
    ).transpose("chain", "draw", ...)
    # At each reported period ``i``, every earlier cohort adds its size times the
    # expected purchases of a customer of its age: ``sum over j <= i of
    # new[i - j] * expected[j]``, the convolution of the two, done per draw.
    reported = np.arange(step - 1, t, step)
    lag = reported[:, None] - np.arange(t)[None, :]
    weights = np.where(lag >= 0, new_customers[np.clip(lag, 0, None)], 0.0)
    predicted = xarray.DataArray(
        expected.to_numpy() @ weights.T,
        dims=("chain", "draw", "period"),
        coords={
            "chain": expected["chain"],
            "draw": expected["draw"],
            "period": np.arange(len(reported)),
        },
    )
    actual = np.cumsum(repeat_purchases[:t])[reported]

    # One row per time unit: the last period of each.
    index: pd.Index | range = range(t // step)
    if set_index_date:
        index = pd.period_range(
            pd.Timestamp("1970-01-01") + pd.Timedelta(days=start),
            periods=t,
            freq=_period_freq(spec),
        )[step - 1 :: step]
    return actual, predicted, index


def _expected_cumulative_transactions(
    model: BetaGeoModel | ParetoNBDModel,
    transactions: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    t: int,
    granularity: str | None = None,
    time_unit: str = "day",
    week_start: str | None = None,
    set_index_date: bool = False,
) -> pd.DataFrame:
    """Aggregate actual and expected cumulative transactions; ``predicted`` is the posterior mean.

    See :func:`_cumulative_transactions_posterior` for the parameters; this returns its
    result as a DataFrame with one row per ``time_unit``.
    """
    actual, predicted, index = _cumulative_transactions_posterior(
        model,
        transactions,
        customer_id_col,
        datetime_col,
        t,
        granularity=granularity,
        time_unit=time_unit,
        week_start=week_start,
        set_index_date=set_index_date,
    )
    return pd.DataFrame(
        {"actual": actual, "predicted": predicted.mean(("chain", "draw")).to_numpy()},
        index=index,
    )


def plot_expected_purchases_over_time(
    model: BetaGeoModel | ParetoNBDModel,
    purchase_history: IntoFrame,
    customer_id_col: str,
    datetime_col: str,
    t: int,
    plot_cumulative: bool = True,
    t_start_eval: int | None = None,
    *,
    hdi_prob: float | Sequence[float] | None = None,
    granularity: str | None = None,
    time_unit: str = "day",
    week_start: str | None = None,
    set_index_date: bool = False,
    title: str | None = None,
    xlabel: str = "Time Periods",
    ylabel: str = "Purchases",
    ax: plt.Axes | None = None,
    **kwargs,
) -> plt.Axes:
    """Plot actual and expected purchases over time for a fitted ``BetaGeoModel`` or ``ParetoNBDModel``.

    This function is based on the formulation on page 8 of [1]_. Specifically, we take only customers who have made
    their first purchase before the specified number of ``t`` time periods, and run
    ``expected_purchases_new_customer()`` for all remaining time periods. Results can be either cumulative or
    incremental.

    Adapted from the legacy ``lifetimes`` library:
    https://github.com/CamDavidsonPilon/lifetimes/blob/master/lifetimes/plotting.py#L392

    Parameters
    ----------
    model :
        A fitted ``BetaGeoModel`` or ``ParetoNBDModel``.
    purchase_history : DataFrame
        Any dataframe supported by Narwhals, containing *customer_id_col* and
        *datetime_col*, which must have a datetime or date dtype.
    customer_id_col : string
        Column in the *purchases* DataFrame denoting the *customer_id*.
    datetime_col :  string
        Column in the *purchases* DataFrame denoting datetimes purchase were made.
    t : int
        Number of periods of ``granularity`` since the earliest purchase to include
        in the plot.
    plot_cumulative : bool
        Default: *True*
        Plot cumulative purchases over time. Set to *False* to plot incremental purchases.
    t_start_eval : int, optional
        If testing model on unobserved data, specify number of time units in training data to add an indicator for
        the start of the testing period.
    hdi_prob : float or sequence of float, optional
        Probability mass of a highest density interval to shade around the predicted line, for example ``0.94``.
        Pass a sequence such as ``[0.5, 0.94]`` to nest several bands, which are drawn widest first so the narrower
        ones read as more opaque. Defaults to *None*, which plots the posterior mean alone.
    granularity : string, optional
        Calendar period in which a customer's purchases count as one transaction:
        ``"day"``, ``"week"``, ``"month"``, ``"quarter"`` or ``"year"``. Defaults to the period
        of ``time_unit``. Use the values the model's data was summarized with in
        :func:`~pymc_marketing.clv.rfm.rfm_summary`.
    time_unit : {"day", "week", "month", "quarter", "year"}, optional
        Unit the model was fitted in. Default ``"day"``. It must be the period of
        ``granularity`` or a whole number of them; the plot then has one point per
        ``time_unit``. Daily periods with a model in weeks work; daily periods with
        a model in months do not, because a month is no whole number of days.
    week_start : string, optional
        First day of the week for weekly periods, e.g. ``"sunday"``. Default
        ``"monday"``. Use the value the model's data was summarized with.
    set_index_date : bool, optional
        Set to True to plot against calendar periods instead of period numbers.
    title : str, optional
        Figure title
    xlabel : str, optional
        Figure xlabel
    ylabel : str, optional
        Figure ylabel
    ax : matplotlib.Axes, optional
        A matplotlib Axes instance. Creates new axes instance by default.
    kwargs
        Additional arguments to pass into the matplotlib.Axes.plot command.

    Returns
    -------
    axes: matplotlib.AxesSubplot

    References
    ----------
    .. [1] Fader, Peter S., Bruce G.S. Hardie, and Ka Lok Lee (2005),
       A Note on Implementing the Pareto/NBD Model in MATLAB.
       http://brucehardie.com/notes/008/
    """
    if ax is None:
        ax = plt.subplot(111)

    actual, predicted, index = _cumulative_transactions_posterior(
        model=model,
        transactions=purchase_history,
        customer_id_col=customer_id_col,
        datetime_col=datetime_col,
        t=t,
        granularity=granularity,
        time_unit=time_unit,
        week_start=week_start,
        set_index_date=set_index_date,
    )

    if not plot_cumulative:
        # A leading gap keeps the incremental plot on the same x-axis as the cumulative one.
        actual = np.diff(actual, prepend=np.nan)
        predicted = predicted.diff("period").reindex(period=predicted["period"])
        if title is None:
            title = "Tracking Incremental Transactions"
    else:
        if title is None:
            title = "Tracking Cumulative Transactions"

    # matplotlib has no Period converter, so calendar periods are drawn at their start.
    x = index.to_timestamp() if isinstance(index, pd.PeriodIndex) else np.asarray(index)

    ax.plot(x, actual, label="actual", **kwargs)
    (predicted_line,) = ax.plot(
        x, predicted.mean(("chain", "draw")).to_numpy(), label="predicted", **kwargs
    )

    if hdi_prob is not None:
        probs = [hdi_prob] if isinstance(hdi_prob, float | int) else list(hdi_prob)
        # Widest first, so that overlapping fills leave the narrower intervals more opaque.
        for prob in sorted(probs, reverse=True):
            # Taken on the differenced draws when incremental: differencing the cumulative
            # bounds would not give an interval on the incremental quantity.
            hdi = az.hdi(predicted, prob=prob, dim=("chain", "draw"))
            ax.fill_between(
                x,
                hdi.sel(ci_bound="lower").to_numpy(),
                hdi.sel(ci_bound="upper").to_numpy(),
                # The next colour in the cycle would be the one `actual` uses.
                color=predicted_line.get_color(),
                alpha=0.25,
                label=f"predicted ({prob:.0%} HDI)",
            )

    if t_start_eval:
        x_vline = x[int(t_start_eval)] if set_index_date else t_start_eval
        ax.axvline(x=x_vline, color="r", linestyle="--")

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    return ax


def plot_expected_purchases_ppc(
    model,
    ppc: str = "posterior",
    max_purchases: int = 10,
    samples: int = 1000,
    random_seed: int = 45,
    ax: plt.Axes | Sequence[plt.Axes] | None = None,
    plot_type: str = "hist",
    **kwargs,
) -> plt.Axes | tuple[plt.Axes, plt.Axes]:
    """Plot a prior or posterior predictive check for the customer purchase frequency distribution.

    ``ParetoNBDModel``, ``BetaGeoBetaBinomModel``, ``BetaGeoModel`` and ``ModifiedBetaGeoModel`` are supported.

    Adapted from legacy ``lifetimes`` library:
    https://github.com/CamDavidsonPilon/lifetimes/blob/master/lifetimes/plotting.py#L25

    Parameters
    ----------
    model : CLVModel
        A built CLV model is required for prior predictive checks, and a fitted model for posterior predictive checks.
    ppc : string, optional
        Type of predictive check to perform. Options are 'prior' or 'posterior'; defaults to 'posterior'.
    max_purchases : int, optional
        Cutoff for bars of purchase counts to plot. Only used when ``plot_type`` is 'hist'. Default is 10.
    samples : int, optional
        Number of samples to draw for prior predictive checks. This is not used for posterior predictive checks.
    random_seed : int, optional
        Random seed to fix sampling results
    ax : matplotlib.Axes or sequence of matplotlib.Axes, optional
        A matplotlib Axes instance, or a pair of Axes when ``plot_type`` is 'ecdf'. Creates new axes
        instance(s) by default.
    plot_type : string, optional
        Type of plot to produce. Options are 'hist' for a bar chart of estimated vs observed purchase
        counts, or 'ecdf' for an ECDF plot with a 95% simultaneous confidence band and a companion
        difference plot.
        Defaults to 'hist'.
    **kwargs
        Additional arguments to pass into the pandas.DataFrame.plot command when ``plot_type`` is
        'hist'. When ``plot_type`` is 'ecdf', ``num_trials`` and ``confidence_level`` can be passed
        to control the confidence band.

    Returns
    -------
    axes : matplotlib.AxesSubplot, or tuple of two matplotlib.AxesSubplot when ``plot_type`` is 'ecdf'

    Notes
    -----
    The confidence band of the 'ecdf' plot assumes a continuous reference CDF, which does not hold
    for integer purchase counts, so its coverage is only approximately the nominal level. It also
    assumes that CDF is known rather than estimated, so it warns when the predictive samples behind
    it are too few relative to the number of customers.
    """
    if plot_type not in ("hist", "ecdf"):
        raise ValueError("Specify 'hist' or 'ecdf' for 'plot_type' parameter.")

    if plot_type == "ecdf":
        if ax is not None and not (
            np.shape(ax) == (2,) and all(isinstance(panel, plt.Axes) for panel in ax)
        ):
            raise ValueError(
                "Specify a sequence of two matplotlib Axes for 'ax' when 'plot_type' is 'ecdf'."
            )
        if max_purchases != 10:
            warnings.warn(
                "'max_purchases' is ignored when 'plot_type' is 'ecdf'.",
                UserWarning,
                stacklevel=2,
            )
    elif ax is None:
        ax = plt.subplot(111)
    elif not isinstance(ax, plt.Axes):
        raise ValueError(
            "Specify a single matplotlib Axes for 'ax' when 'plot_type' is 'hist'."
        )

    match ppc:
        # TODO: Revisit prior logic after adding PPC support for CLVModels in ModelBuilder
        case "prior":
            prior_idata = pm.sample_prior_predictive(
                draws=samples,
                model=model.model,
                random_seed=random_seed,
            )

            # obs_var must be retrieved from prior_idata if model has not been fit
            obs_freq = prior_idata.observed_data[Var.RECENCY_FREQUENCY].sel(
                {Dim.OBS_VAR: Col.FREQUENCY}
            )
            ppc_freq = prior_idata.prior_predictive[Var.RECENCY_FREQUENCY].sel(
                {Dim.OBS_VAR: Col.FREQUENCY}
            )
            title = "Prior Predictive Check for Customer Frequency"
            title_prefix = "Prior Predictive"
        case "posterior":
            obs_freq = model.idata.observed_data[Var.RECENCY_FREQUENCY].sel(
                {Dim.OBS_VAR: Col.FREQUENCY}
            )
            # n_samples only takes effect for a point-estimate fit, where the posterior holds a
            # single draw; a sampled posterior already provides (chain * draw * customer) samples.
            # Only the ECDF band needs a precise reference CDF, so only it pays for the extra draws.
            ppc_freq = model.distribution_new_customer_recency_frequency(
                random_seed=random_seed,
                n_samples=_REFERENCE_DRAWS if plot_type == "ecdf" else 1,
            ).sel({Dim.OBS_VAR: Col.FREQUENCY})
            title = "Posterior Predictive Check for Customer Frequency"
            title_prefix = "Posterior Predictive"
        case _:
            raise NameError("Specify 'prior' or 'posterior' for 'ppc' parameter.")

    if plot_type == "ecdf":
        return _plot_expected_purchases_ecdf(
            observed=obs_freq.values.ravel(),
            ppc=ppc_freq.values.ravel(),
            title_prefix=title_prefix,
            random_seed=random_seed,
            ax=ax,
            **kwargs,
        )

    # convert estimated and observed xarrays into dataframes for plotting
    estimated = ppc_freq.to_dataframe().value_counts(normalize=True).sort_index()
    observed = obs_freq.to_dataframe().value_counts(normalize=True).sort_index()

    # PPC histogram plot
    ax = pd.DataFrame(
        {
            "Estimated": estimated.reset_index()["proportion"].head(max_purchases),
            "Observed": observed.reset_index()["proportion"].head(max_purchases),
        },
    ).plot(
        kind="bar",
        ax=ax,
        title=title,
        xlabel="Repeat Purchases",
        ylabel="% of Customer Population",
        rot=0.0,
        **kwargs,
    )
    return ax


def _plot_expected_purchases_ecdf(
    observed: np.ndarray,
    ppc: np.ndarray,
    title_prefix: str,
    random_seed: int,
    ax: plt.Axes | Sequence[plt.Axes] | None = None,
    num_trials: int = 500,
    confidence_level: float = 0.95,
) -> tuple[plt.Axes, plt.Axes]:
    """Plot an ECDF plot and companion difference plot against a simultaneous confidence band.

    The band of Sailynoja et al. (2021) assumes a continuous reference CDF, which does not hold for
    integer purchase counts, so its coverage is only approximately the nominal level.

    It also assumes the reference CDF is known rather than estimated. ``ppc`` therefore has to hold
    many more samples than ``observed``; otherwise both curves carry sampling error of the same
    order and the band comes out too narrow, failing models that fit perfectly well. Warns rather
    than raising when it does not, since the plot is still readable and a short fit is a legitimate
    thing to want to look at.
    """
    if observed.min() == observed.max():
        raise ValueError(
            "An ECDF plot requires more than one distinct observed purchase count."
        )

    if len(ppc) < _MIN_PPC_RATIO * len(observed):
        warnings.warn(
            "The confidence band treats the predictive CDF as known, which needs at least "
            f"{_MIN_PPC_RATIO} predictive samples per observation; got "
            f"{len(ppc) / len(observed):.3g}. The band is too narrow, so a well-fitting model can "
            "fall outside it. Increase 'samples' for a prior check, or fit the model with more "
            "draws for a posterior check.",
            UserWarning,
            stacklevel=3,
        )

    if ax is None:
        _, (ax_ecdf, ax_diff) = plt.subplots(2, 1, layout="constrained")
    else:
        ax_ecdf, ax_diff = ax

    rng = np.random.default_rng(random_seed)
    # purchase counts are integers, so evaluate on the attainable counts
    x = np.arange(observed.min(), observed.max() + 1)
    # reference cdf estimated from the (prior or posterior) predictive samples
    z = compute_ecdf(ppc, x)
    n = len(observed)
    # simulation-based simultaneous confidence band of Sailynoja et al. (2021)
    gamma = simulate_confidence_bands(
        n_draws=n,
        n_chains=1,
        eval_points=z,
        prob=confidence_level,
        n_simulations=num_trials,
        rng=rng,
    )
    lower, upper = get_pointwise_confidence_band(gamma, n, z)

    band_label = f"{confidence_level * 100:.4g}% simultaneous band"
    observed_ecdf = compute_ecdf(observed, x)

    ax_ecdf.step(x, observed_ecdf, where="post", label="Observed")
    ax_ecdf.fill_between(x, lower, upper, step="post", alpha=0.2, label=band_label)
    ax_ecdf.set_title(f"{title_prefix} ECDF Plot")
    ax_ecdf.set_xlabel("Purchases per Customer")
    ax_ecdf.set_ylabel("Proportion of Customers")
    ax_ecdf.legend()

    ax_diff.step(x, observed_ecdf - z, where="post", label="Observed")
    ax_diff.fill_between(
        x, lower - z, upper - z, step="post", alpha=0.2, label=band_label
    )
    ax_diff.set_title(f"{title_prefix} Difference Plot")
    ax_diff.set_xlabel("Purchases per Customer")
    ax_diff.set_ylabel("Deviation from Expected Proportion")
    ax_diff.legend()

    return ax_ecdf, ax_diff


def _force_aspect(ax: plt.Axes, aspect=1):
    im = ax.get_images()
    extent = im[0].get_extent()
    ax.set_aspect(abs((extent[1] - extent[0]) / (extent[3] - extent[2])) / aspect)

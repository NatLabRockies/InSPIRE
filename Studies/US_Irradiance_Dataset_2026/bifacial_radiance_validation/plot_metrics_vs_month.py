"""
Plot MBD and RMSE vs Month by Location

Generates per-location line plots of mean bias difference and RMSE vs calendar month,
one line per setup, from a pre-calculated monthly statistics CSV
(e.g. comparison_results_by_month_gid_setup.csv from compare_datasets.py).

Writes separate absolute (W/m²) and percent (%) PNGs for MBD and RMSE per location
(filenames include mbd / rmse tags).

Usage:
    python plot_metrics_vs_month.py
    python plot_metrics_vs_month.py --month-csv comparison_results_by_month_gid_setup.csv
    python plot_metrics_vs_month.py --month-csv comparison_results_by_month_gid_setup.csv --output comparison_results
"""

import argparse
import calendar
import math
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator


def _racking_linestyle(setup):
    """Linestyle by racking group: 1–5 solid, 6–10 dashed, 11 dash-dot."""
    s = int(setup)
    if 1 <= s <= 5:
        return '-'
    if 6 <= s <= 10:
        return '--'
    if s == 11:
        return '-.'
    return ':'


def _padded_round10_ylim(ymin, ymax, pad_frac=0.05, floor_at_zero=True):
    """Expand data range with padding, then round outward to multiples of 10."""
    span = ymax - ymin
    pad = span * pad_frac if span > 0 else 10.0
    lo = math.floor((ymin - pad) / 10.0) * 10.0
    hi = math.ceil((ymax + pad) / 10.0) * 10.0
    if floor_at_zero:
        lo = max(0.0, lo)
    if hi <= lo:
        hi = lo + 10.0
    return lo, hi


def plot_metrics_vs_month(month_summary_by_gid_setup_df, output_file=None):
    """
    Plot MBD and RMSE vs month of year, one single-axes figure per metric.

    Writes absolute (W/m²) and percent (%) figures for MBD and RMSE separately,
    with one line per setup/configuration. Linestyle encodes racking group
    (1–5 / 6–10 / 11). Canvas and axis/tick label sizes match irradiance heatmaps.

    Parameters
    ----------
    month_summary_by_gid_setup_df : pd.DataFrame
        DataFrame with columns gid, setup, month, and absolute and/or percent metrics
    output_file : str, optional
        Base output path (PNGs saved with metric, unit, and location suffixes)

    Returns
    -------
    list of str
        Paths to saved plot files (may be empty if plotting failed)
    """
    if len(month_summary_by_gid_setup_df) == 0:
        warnings.warn("No data available for plotting metrics vs month")
        return []

    base_required = ['gid', 'setup', 'month']
    missing_base = [c for c in base_required if c not in month_summary_by_gid_setup_df.columns]
    if missing_base:
        warnings.warn(f"Missing required columns: {missing_base}")
        return []

    metric_modes = []
    if all(c in month_summary_by_gid_setup_df.columns for c in ('MBD_absolute', 'RMSE_absolute')):
        metric_modes.append({
            'name': 'absolute',
            'file_infix': 'metrics_vs_month',
            'metrics': [
                {
                    'col': 'MBD_absolute',
                    'ylabel': 'Mean Bias Difference (W/m²)',
                    'tag': 'mbd',
                    'zero_line': True,
                },
                {
                    'col': 'RMSE_absolute',
                    'ylabel': 'Root Mean Squared Error (W/m²)',
                    'tag': 'rmse',
                    'zero_line': False,
                },
            ],
        })
    else:
        warnings.warn("Missing MBD_absolute/RMSE_absolute; skipping absolute plots")

    if all(c in month_summary_by_gid_setup_df.columns for c in ('MBD_percent', 'RMSE_percent')):
        metric_modes.append({
            'name': 'percent',
            'file_infix': 'metrics_vs_month_percent',
            'metrics': [
                {
                    'col': 'MBD_percent',
                    'ylabel': 'Mean Bias Difference (%)',
                    'tag': 'mbd',
                    'zero_line': True,
                },
                {
                    'col': 'RMSE_percent',
                    'ylabel': 'Root Mean Squared Error (%)',
                    'tag': 'rmse',
                    'zero_line': False,
                },
            ],
        })
    else:
        warnings.warn("Missing MBD_percent/RMSE_percent; skipping percent plots")

    if not metric_modes:
        return []

    locations = [
        (347412, 'Tucson, AZ', 'tucson_az'),
        (138250, 'Seattle, WA', 'seattle_wa'),
        (481324, 'Fort Peck, MT', 'fort_peck_mt'),
    ]

    if output_file is None:
        base_path = ''
    elif output_file.endswith('.csv'):
        base_path = output_file.replace('.csv', '')
    elif output_file.endswith('.png'):
        base_path = output_file.replace('.png', '')
    else:
        base_path = output_file

    tab10 = list(plt.cm.tab10.colors)
    n_colors = len(tab10)
    months = list(range(1, 13))
    month_labels = [calendar.month_abbr[m] for m in months]

    # Shared absolute RMSE y-limits: Seattle min → Tucson max (all locations)
    rmse_abs_ylim = None
    if 'RMSE_absolute' in month_summary_by_gid_setup_df.columns:
        tucson_rmse = month_summary_by_gid_setup_df.loc[
            month_summary_by_gid_setup_df['gid'] == 347412, 'RMSE_absolute'
        ].dropna()
        seattle_rmse = month_summary_by_gid_setup_df.loc[
            month_summary_by_gid_setup_df['gid'] == 138250, 'RMSE_absolute'
        ].dropna()
        if len(tucson_rmse) and len(seattle_rmse):
            rmse_abs_ylim = _padded_round10_ylim(
                float(seattle_rmse.min()), float(tucson_rmse.max())
            )

    saved_paths = []

    for gid, location_name, slug in locations:
        loc_data = month_summary_by_gid_setup_df[
            month_summary_by_gid_setup_df['gid'] == gid
        ].copy()

        if len(loc_data) == 0:
            warnings.warn(f"No monthly data for gid {gid} ({location_name})")
            continue

        setups = sorted(loc_data['setup'].unique())

        for mode in metric_modes:
            for metric in mode['metrics']:
                fig, ax = plt.subplots(figsize=(4, 3))
                ax.set_title(location_name, fontsize=16, fontweight='bold')

                handles = []
                labels = []

                for i, setup in enumerate(setups):
                    setup_data = loc_data[loc_data['setup'] == setup].sort_values('month')
                    color = tab10[i % n_colors]
                    linestyle = _racking_linestyle(setup)

                    values = setup_data.set_index('month').reindex(months)[metric['col']]
                    label = str(int(setup)) if float(setup) == int(setup) else str(setup)

                    (line,) = ax.plot(
                        months, values.values,
                        linewidth=2, marker='', color=color, linestyle=linestyle,
                        alpha=0.7, label=label
                    )
                    handles.append(line)
                    labels.append(label)

                ax.set_xlabel('Month', fontsize=10)
                ax.set_ylabel(metric['ylabel'], fontsize=10)
                ax.tick_params(axis='both', labelsize=8)
                ax.grid(True, alpha=0.3)
                if metric['zero_line']:
                    ax.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
                ax.set_xlim(0.5, 12.5)
                ax.set_xticks(months)
                ax.set_xticklabels(month_labels)
                if metric['col'] == 'RMSE_absolute' and rmse_abs_ylim is not None:
                    ax.set_ylim(*rmse_abs_ylim)
                    ax.yaxis.set_major_locator(MultipleLocator(20))

                fig.subplots_adjust(right=0.82)
                fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.84, 0.5),
                           fontsize=9, title='Config')

                infix = mode['file_infix']
                tag = metric['tag']
                if base_path:
                    plot_path = f'{base_path}_{infix}_{tag}_{slug}.png'
                else:
                    plot_path = f'{infix}_{tag}_{slug}.png'

                plt.savefig(plot_path, dpi=300, bbox_inches='tight')
                print(
                    f"Metrics vs month ({mode['name']}, {tag}) plot saved to: {plot_path}"
                )
                plt.close()
                saved_paths.append(plot_path)

    return saved_paths


def main():
    """Command-line interface for monthly metrics plots."""
    parser = argparse.ArgumentParser(
        description='Plot MBD and RMSE vs month by location from a monthly statistics CSV '
                    '(separate absolute and percent PNGs for each metric)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python plot_metrics_vs_month.py
  python plot_metrics_vs_month.py --month-csv comparison_results_by_month_gid_setup.csv
  python plot_metrics_vs_month.py --month-csv comparison_results_by_month_gid_setup.csv --output comparison_results
        """
    )

    parser.add_argument(
        '--month-csv',
        type=str,
        default='comparison_results_by_month_gid_setup.csv',
        help='Path to month statistics by GID and setup CSV (default: comparison_results_by_month_gid_setup.csv)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Base output path for location PNGs (absolute and percent MBD/RMSE; default: derived from CSV filename)'
    )

    args = parser.parse_args()

    print(f"Loading month statistics from: {args.month_csv}")
    month_df = pd.read_csv(args.month_csv)

    if args.output is None:
        csv_path = Path(args.month_csv)
        base_stem = csv_path.stem.replace('_by_month_gid_setup', '')
        output_file = str(csv_path.parent / base_stem)
    else:
        output_file = args.output

    plot_paths = plot_metrics_vs_month(month_df, output_file=output_file)

    print("\n" + "=" * 60)
    print("Plot generation complete!")
    print("=" * 60)
    for path in plot_paths:
        print(f"Monthly plot saved to: {path}")

    return plot_paths


if __name__ == "__main__":
    main()

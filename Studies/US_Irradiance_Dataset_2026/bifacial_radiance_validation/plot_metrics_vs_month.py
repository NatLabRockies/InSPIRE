"""
Plot MBD and RMSE vs Month by Location

Generates per-location line plots of mean bias difference and RMSE vs calendar month,
one line per setup, from a pre-calculated monthly statistics CSV
(e.g. comparison_results_by_month_gid_setup.csv from compare_datasets.py).

Usage:
    python plot_metrics_vs_month.py
    python plot_metrics_vs_month.py --month-csv comparison_results_by_month_gid_setup.csv
    python plot_metrics_vs_month.py --month-csv comparison_results_by_month_gid_setup.csv --output comparison_results
"""

import argparse
import calendar
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_metrics_vs_month(month_summary_by_gid_setup_df, output_file=None):
    """
    Plot MBD_absolute and RMSE_absolute vs month of year, one figure per location.

    Each location figure has two subplots: MBD (left) and RMSE (right), with one
    line per setup/configuration (no cross-setup weighting).

    Parameters
    ----------
    month_summary_by_gid_setup_df : pd.DataFrame
        DataFrame with columns gid, setup, month, MBD_absolute, RMSE_absolute
    output_file : str, optional
        Base output path (three PNGs saved with location suffixes)

    Returns
    -------
    list of str
        Paths to saved plot files (may be empty if plotting failed)
    """
    if len(month_summary_by_gid_setup_df) == 0:
        warnings.warn("No data available for plotting metrics vs month")
        return []

    required_cols = ['gid', 'setup', 'month', 'MBD_absolute', 'RMSE_absolute']
    missing_cols = [col for col in required_cols if col not in month_summary_by_gid_setup_df.columns]
    if missing_cols:
        warnings.warn(f"Missing required columns: {missing_cols}")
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
    linestyles = ['-', '--', '-.', ':']
    n_colors = len(tab10)
    months = list(range(1, 13))
    month_labels = [calendar.month_abbr[m] for m in months]

    saved_paths = []

    for gid, location_name, slug in locations:
        loc_data = month_summary_by_gid_setup_df[
            month_summary_by_gid_setup_df['gid'] == gid
        ].copy()

        if len(loc_data) == 0:
            warnings.warn(f"No monthly data for gid {gid} ({location_name})")
            continue

        setups = sorted(loc_data['setup'].unique())
        n_setups = len(setups)

        fig, (ax_mbd, ax_rmse) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle(f'Error Metrics vs Month — {location_name}',
                     fontsize=16, fontweight='bold')

        handles = []
        labels = []

        for i, setup in enumerate(setups):
            setup_data = loc_data[loc_data['setup'] == setup].sort_values('month')
            color = tab10[i % n_colors]
            linestyle = linestyles[i // n_colors] if n_setups > n_colors else '-'

            mbd_by_month = setup_data.set_index('month').reindex(months)['MBD_absolute']
            rmse_by_month = setup_data.set_index('month').reindex(months)['RMSE_absolute']

            label = str(int(setup)) if float(setup) == int(setup) else str(setup)

            (line_mbd,) = ax_mbd.plot(
                months, mbd_by_month.values,
                'o-', linewidth=2, markersize=6, color=color, linestyle=linestyle,
                alpha=0.7, label=label
            )
            ax_rmse.plot(
                months, rmse_by_month.values,
                's-', linewidth=2, markersize=6, color=color, linestyle=linestyle,
                alpha=0.7, label=label
            )
            handles.append(line_mbd)
            labels.append(label)

        ax_mbd.set_xlabel('Month', fontsize=10)
        ax_mbd.set_ylabel('Mean Bias Difference (W/m²)', fontsize=10)
        ax_mbd.set_title('MBD (Absolute) vs Month', fontweight='bold', fontsize=12)
        ax_mbd.grid(True, alpha=0.3)
        ax_mbd.axhline(y=0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        ax_mbd.set_xlim(0.5, 12.5)
        ax_mbd.set_xticks(months)
        ax_mbd.set_xticklabels(month_labels)

        ax_rmse.set_xlabel('Month', fontsize=10)
        ax_rmse.set_ylabel('Root Mean Squared Error (W/m²)', fontsize=10)
        ax_rmse.set_title('RMSE (Absolute) vs Month', fontweight='bold', fontsize=12)
        ax_rmse.grid(True, alpha=0.3)
        ax_rmse.set_xlim(0.5, 12.5)
        ax_rmse.set_xticks(months)
        ax_rmse.set_xticklabels(month_labels)

        fig.subplots_adjust(right=0.82)
        fig.legend(handles, labels, loc='center left', bbox_to_anchor=(0.84, 0.5),
                   fontsize=9, title='Setup')

        if base_path:
            plot_path = f'{base_path}_metrics_vs_month_{slug}.png'
        else:
            plot_path = f'metrics_vs_month_{slug}.png'

        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"Metrics vs month plot saved to: {plot_path}")
        plt.close()
        saved_paths.append(plot_path)

    return saved_paths


def main():
    """Command-line interface for monthly metrics plots."""
    parser = argparse.ArgumentParser(
        description='Plot MBD and RMSE vs month by location from a monthly statistics CSV',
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
        help='Base output path for the three location PNGs (default: derived from CSV filename)'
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
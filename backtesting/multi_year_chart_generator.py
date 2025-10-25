# ultimate_chart_generator.py
"""
Ultimate Chart Generator - Creates 7 professional charts:
1-3: Line charts for each year (2022, 2023, 2024)
4-6: Bar charts for each year across timeframes
7: Annual return comparison across all years
"""

import re
import argparse
import os
import warnings
from typing import Dict, List, Tuple
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

# Suppress all matplotlib warnings
warnings.filterwarnings("ignore")
import matplotlib

matplotlib.use('Agg')

# =========================
# Configuration & Styling
# =========================

plt.style.use('default')
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans', 'Liberation Sans', 'sans-serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

COLORS = {
    'expected': '#1f77b4',  # Blue
    'realized': '#ff7f0e',  # Orange
    'grid': '#e0e0e0',
    'text': '#2c2c2c',
    'background': '#ffffff',
    'positive': '#2ca02c',
    'negative': '#d62728'
}

CHART_CONFIG = {
    'line_figure_size': (16, 10),
    'bar_figure_size': (14, 10),
    'annual_figure_size': (16, 8),
    'dpi': 150,
    'font_size_title': 18,
    'font_size_subtitle': 14,
    'font_size_labels': 12,
    'line_width': 3,
    'marker_size': 10,
    'bar_width': 0.35
}

# =========================
# Log Parsing (Same as before)
# =========================

SECTION_PATTERNS = {
    "monthly": re.compile(r"MONTHLY\s+FORECASTS.*?(\d+).*?periods", re.IGNORECASE | re.DOTALL),
    "quarterly": re.compile(r"QUARTERLY\s+FORECASTS.*?(\d+).*?periods", re.IGNORECASE | re.DOTALL),
    "half": re.compile(r"HALF-YEAR\s+FORECASTS.*?(\d+).*?periods", re.IGNORECASE | re.DOTALL),
    "yearly": re.compile(r"YEARLY\s+FORECAST.*?(\d+).*?period", re.IGNORECASE | re.DOTALL),
}

LINE_PATTERN = re.compile(
    r"^(\d{4}-\d{2})\s*\|\s*.*?\|\s*exp=([+\-]?\d+\.?\d*)%\s*\|\s*real=([+\-]?\d+\.?\d*)%",
    re.IGNORECASE | re.MULTILINE
)


def parse_backtester_log(log_path: str, year: int = None) -> Dict[str, pd.DataFrame]:
    """Parse backtester log and extract Expected vs Realized data"""

    print(f"Parsing log file: {log_path}")

    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Log file not found: {log_path}")

    with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()

    content = content.replace('\r\n', '\n').replace('\r', '\n')

    current_section = None
    data_buckets = {"monthly": [], "quarterly": [], "half": [], "yearly": []}

    lines = content.split('\n')

    for line_num, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue

        # Detect section changes
        for section_name, pattern in SECTION_PATTERNS.items():
            if pattern.search(line):
                current_section = section_name
                print(f"  Found {section_name.upper()} section")
                break

        # Parse data lines
        if current_section:
            match = LINE_PATTERN.match(line)
            if match:
                period = match.group(1)
                exp = float(match.group(2)) / 100.0
                real = float(match.group(3)) / 100.0

                if year is None or period.startswith(f"{year}-"):
                    data_buckets[current_section].append({
                        "period": period,
                        "exp": exp,
                        "real": real,
                        "gap": real - exp
                    })

    # Convert to DataFrames
    result = {}
    for section, data in data_buckets.items():
        if data:
            df = pd.DataFrame(data)
            df = df.sort_values("period").reset_index(drop=True)

            if section == "monthly":
                df["label"] = pd.to_datetime(df["period"] + "-01").dt.strftime("%b")
                df["pos"] = pd.to_datetime(df["period"] + "-01").dt.month
            elif section == "quarterly":
                df["label"] = pd.to_datetime(df["period"] + "-01").dt.quarter.map({
                    2: "Q2", 3: "Q3", 4: "Q4", 1: "Q1"
                })
                df["pos"] = pd.to_datetime(df["period"] + "-01").dt.quarter
            elif section == "half":
                df["label"] = df["period"].apply(lambda p: "H1" if p.endswith("06") else "H2")
                df["pos"] = df["period"].apply(lambda p: 1 if p.endswith("06") else 2)
            elif section == "yearly":
                df["label"] = df["period"].str[:4]
                df["pos"] = 1

            result[section] = df
            print(f"  {section.capitalize()}: {len(df)} periods")
        else:
            result[section] = pd.DataFrame()

    return result


# =========================
# Chart 1-3: Line Charts for Each Year
# =========================

def create_line_chart_for_year(data_dict: Dict, year: int, output_path: str):
    """Create clean line chart with 4 timeframes for one year"""

    print(f"Creating line chart for {year}")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=CHART_CONFIG['line_figure_size'])
    fig.suptitle(f'Expected vs Realized Performance - {year}',
                 fontsize=CHART_CONFIG['font_size_title'], fontweight='bold', y=0.95)

    timeframes = [
        (ax1, data_dict["monthly"], "Monthly Performance", "monthly"),
        (ax2, data_dict["quarterly"], "Quarterly Performance", "quarterly"),
        (ax3, data_dict["half"], "Half-Year Performance", "half"),
        (ax4, data_dict["yearly"], "Yearly Performance", "yearly")
    ]

    for ax, df, title, tf_type in timeframes:
        create_line_subplot(ax, df, title, tf_type)

    plt.tight_layout()
    plt.savefig(output_path, dpi=CHART_CONFIG['dpi'], bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"  Saved: {output_path}")
    plt.close()


def create_line_subplot(ax, df: pd.DataFrame, title: str, timeframe: str):
    """Create individual line subplot"""

    if df.empty:
        ax.text(0.5, 0.5, f"No {timeframe} Data", ha='center', va='center',
                transform=ax.transAxes, fontsize=14, color='gray')
        ax.set_title(title, fontsize=CHART_CONFIG['font_size_subtitle'], fontweight='bold')
        return

    # Set up x-axis
    if timeframe == "monthly":
        x_ticks = list(range(1, 13))
        x_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                    'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    elif timeframe == "quarterly":
        x_ticks = [1, 2, 3, 4]
        x_labels = ['Q1', 'Q2', 'Q3', 'Q4']
    elif timeframe == "half":
        x_ticks = [1, 2]
        x_labels = ['H1', 'H2']
    else:  # yearly
        x_ticks = [1]
        x_labels = ['Year']

    # Plot lines
    ax.plot(df["pos"], df["exp"] * 100,
            color=COLORS['expected'], linewidth=CHART_CONFIG['line_width'],
            marker='o', markersize=CHART_CONFIG['marker_size'],
            label='Expected', markerfacecolor='white', markeredgewidth=2)

    ax.plot(df["pos"], df["real"] * 100,
            color=COLORS['realized'], linewidth=CHART_CONFIG['line_width'],
            marker='s', markersize=CHART_CONFIG['marker_size'],
            label='Realized', markerfacecolor='white', markeredgewidth=2)

    # Formatting
    ax.set_title(title, fontsize=CHART_CONFIG['font_size_subtitle'], fontweight='bold', pad=15)
    ax.set_ylabel("Return (%)", fontsize=CHART_CONFIG['font_size_labels'])
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=1))

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(min(x_ticks) - 0.5, max(x_ticks) + 0.5)

    ax.axhline(0, color='black', linewidth=1, alpha=0.8)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax.legend(fontsize=CHART_CONFIG['font_size_labels'], loc='best')

    # Add value labels
    for pos, exp_val, real_val in zip(df["pos"], df["exp"] * 100, df["real"] * 100):
        ax.annotate(f'{exp_val:.1f}%', (pos, exp_val),
                    textcoords="offset points", xytext=(0, 8),
                    ha='center', fontsize=9, alpha=0.8, color=COLORS['expected'])
        ax.annotate(f'{real_val:.1f}%', (pos, real_val),
                    textcoords="offset points", xytext=(0, -15),
                    ha='center', fontsize=9, alpha=0.8, color=COLORS['realized'])


# =========================
# Chart 4-6: Bar Charts for Each Year
# =========================

def create_bar_chart_for_year(data_dict: Dict, year: int, output_path: str):
    """Create bar chart comparison across all timeframes for one year"""

    print(f"Creating bar chart for {year}")

    # Collect data for all timeframes
    timeframe_data = []
    timeframe_labels = []

    # Monthly
    if not data_dict["monthly"].empty:
        monthly_exp = data_dict["monthly"]["exp"].sum() * 100
        monthly_real = data_dict["monthly"]["real"].sum() * 100
        timeframe_data.append(("Monthly", monthly_exp, monthly_real))

    # Quarterly
    if not data_dict["quarterly"].empty:
        quarterly_exp = data_dict["quarterly"]["exp"].sum() * 100
        quarterly_real = data_dict["quarterly"]["real"].sum() * 100
        timeframe_data.append(("Quarterly", quarterly_exp, quarterly_real))

    # Half-year
    if not data_dict["half"].empty:
        half_exp = data_dict["half"]["exp"].sum() * 100
        half_real = data_dict["half"]["real"].sum() * 100
        timeframe_data.append(("Half-Year", half_exp, half_real))

    # Yearly
    if not data_dict["yearly"].empty:
        yearly_exp = data_dict["yearly"]["exp"].iloc[0] * 100
        yearly_real = data_dict["yearly"]["real"].iloc[0] * 100
        timeframe_data.append(("Yearly", yearly_exp, yearly_real))

    if not timeframe_data:
        print(f"  No data for {year}")
        return

    # Create bar chart
    fig, ax = plt.subplots(figsize=CHART_CONFIG['bar_figure_size'])

    labels = [item[0] for item in timeframe_data]
    expected_values = [item[1] for item in timeframe_data]
    realized_values = [item[2] for item in timeframe_data]

    x = np.arange(len(labels))
    width = CHART_CONFIG['bar_width']

    bars1 = ax.bar(x - width / 2, expected_values, width,
                   label='Expected', color=COLORS['expected'], alpha=0.8)
    bars2 = ax.bar(x + width / 2, realized_values, width,
                   label='Realized', color=COLORS['realized'], alpha=0.8)

    # Formatting
    ax.set_title(f'Annual Returns Across Timeframes - {year}',
                 fontsize=CHART_CONFIG['font_size_title'], fontweight='bold', pad=20)
    ax.set_ylabel('Annual Return (%)', fontsize=CHART_CONFIG['font_size_labels'])
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend(fontsize=CHART_CONFIG['font_size_labels'])
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(0, color='black', linewidth=1)

    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.1f}%',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=CHART_CONFIG['dpi'], bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"  Saved: {output_path}")
    plt.close()


# =========================
# Chart 7: Annual Return Comparison
# =========================

def create_annual_comparison_chart(all_data: Dict[int, Dict], output_path: str):
    """Create comprehensive annual return comparison across all years"""

    print("Creating annual comparison chart")

    years = sorted(all_data.keys())
    timeframes = ['Monthly', 'Quarterly', 'Half-Year', 'Yearly']

    fig, axes = plt.subplots(2, 2, figsize=CHART_CONFIG['annual_figure_size'])
    fig.suptitle('Annual Return Comparison: Expected vs Realized (2022-2024)',
                 fontsize=CHART_CONFIG['font_size_title'], fontweight='bold', y=0.95)

    axes = axes.flatten()

    for i, timeframe in enumerate(timeframes):
        ax = axes[i]

        # Collect data for this timeframe
        expected_data = []
        realized_data = []

        for year in years:
            tf_key = timeframe.lower().replace('-', '').replace('year', '')
            if tf_key == 'halfyear':
                tf_key = 'half'

            df = all_data[year].get(tf_key, pd.DataFrame())

            if not df.empty:
                if timeframe == 'Yearly':
                    exp_val = df['exp'].iloc[0] * 100
                    real_val = df['real'].iloc[0] * 100
                else:
                    exp_val = df['exp'].sum() * 100
                    real_val = df['real'].sum() * 100

                expected_data.append(exp_val)
                realized_data.append(real_val)
            else:
                expected_data.append(0)
                realized_data.append(0)

        # Create bars
        x = np.arange(len(years))
        width = 0.35

        bars1 = ax.bar(x - width / 2, expected_data, width,
                       label='Expected', color=COLORS['expected'], alpha=0.8)
        bars2 = ax.bar(x + width / 2, realized_data, width,
                       label='Realized', color=COLORS['realized'], alpha=0.8)

        ax.set_title(f'{timeframe} Returns', fontsize=CHART_CONFIG['font_size_subtitle'],
                     fontweight='bold')
        ax.set_ylabel('Annual Return (%)', fontsize=CHART_CONFIG['font_size_labels'])
        ax.set_xticks(x)
        ax.set_xticklabels(years)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        ax.axhline(0, color='black', linewidth=1)

        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if abs(height) > 0.1:  # Only show non-zero values
                    ax.annotate(f'{height:.1f}%',
                                xy=(bar.get_x() + bar.get_width() / 2, height),
                                xytext=(0, 3 if height >= 0 else -15),
                                textcoords="offset points",
                                ha='center', va='bottom' if height >= 0 else 'top',
                                fontsize=9, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=CHART_CONFIG['dpi'], bbox_inches='tight',
                facecolor='white', edgecolor='none')
    print(f"  Saved: {output_path}")
    plt.close()


# =========================
# Main Generation Function
# =========================

def generate_ultimate_charts(log_files: Dict[int, str], output_dir: str = "ultimate_charts"):
    """Generate all 7 professional charts"""

    print(f"\nStarting ultimate chart generation")
    print(f"Output directory: {output_dir}")

    os.makedirs(output_dir, exist_ok=True)

    all_year_data = {}

    # Parse all data first
    for year, log_path in log_files.items():
        try:
            print(f"\nProcessing {year} data...")
            data = parse_backtester_log(log_path, year)
            all_year_data[year] = data
        except Exception as e:
            print(f"Error processing {year}: {str(e)}")
            continue

    print(f"\nGenerating 7 professional charts...")

    # Charts 1-3: Line charts for each year
    for year in sorted(all_year_data.keys()):
        output_path = os.path.join(output_dir, f"01_Line_Chart_{year}.png")
        create_line_chart_for_year(all_year_data[year], year, output_path)

    # Charts 4-6: Bar charts for each year
    for year in sorted(all_year_data.keys()):
        output_path = os.path.join(output_dir, f"02_Bar_Chart_{year}.png")
        create_bar_chart_for_year(all_year_data[year], year, output_path)

    # Chart 7: Annual comparison
    if all_year_data:
        output_path = os.path.join(output_dir, f"03_Annual_Comparison.png")
        create_annual_comparison_chart(all_year_data, output_path)

    print(f"\nUltimate chart generation completed!")
    print(f"Generated 7 professional charts in: {os.path.abspath(output_dir)}")


# =========================
# CLI Interface
# =========================

def main():
    parser = argparse.ArgumentParser(description="Generate 7 ultimate professional charts")

    parser.add_argument("--log-2022", type=str, help="Path to 2022 log file")
    parser.add_argument("--log-2023", type=str, help="Path to 2023 log file")
    parser.add_argument("--log-2024", type=str, help="Path to 2024 log file")
    parser.add_argument("--output-dir", type=str, default="ultimate_charts", help="Output directory")

    args = parser.parse_args()

    log_files = {}
    if args.log_2022:
        log_files[2022] = args.log_2022
    if args.log_2023:
        log_files[2023] = args.log_2023
    if args.log_2024:
        log_files[2024] = args.log_2024

    if not log_files:
        print("No log files specified. Use --help for usage information.")
        return

    generate_ultimate_charts(log_files, args.output_dir)


if __name__ == "__main__":
    main()
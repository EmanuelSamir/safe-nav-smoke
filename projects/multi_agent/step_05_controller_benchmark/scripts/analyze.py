import os
import sys
import glob

import matplotlib.pyplot as plt
import pandas as pd

def find_latest_results_dir(project_root):
    """Scans outputs/benchmark to find the latest timestamped folder."""
    benchmark_root = project_root
    if not os.path.exists(benchmark_root):
        return None

    subdirs = []
    # outputs/benchmark is structured as outputs/benchmark/YYYY-MM-DD/HH-MM-SS
    for date_dir in os.listdir(benchmark_root):
        date_path = os.path.join(benchmark_root, date_dir)
        if os.path.isdir(date_path):
            for time_dir in os.listdir(date_path):
                time_path = os.path.join(date_path, time_dir)
                if os.path.isdir(time_path) and glob.glob(os.path.join(time_path, "episodes_results_*.csv")):
                    subdirs.append(time_path)

    if not subdirs:
        return None

    # Return the one with the latest modification time
    return max(subdirs, key=os.path.getmtime)


def main():
    import yaml
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..")))
    from projects.multi_agent.step_05_controller_benchmark.schema import BenchmarkConfig
    
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../..", "outputs/multi_agent_experiment/benchmark_controller"))
    config_path = os.path.join(os.path.dirname(__file__), "../", "benchmark_config.yaml")
    
    with open(config_path, "r") as f:
        yaml_data = yaml.safe_load(f)
    benchmark_cfg = BenchmarkConfig(**yaml_data)

    output_dir = benchmark_cfg.run.output_dir
    if output_dir is None:
        print(project_root)
        output_dir = find_latest_results_dir(project_root)
        if output_dir is None:
            print("Error: No benchmark results found. Run a benchmark first.")
            sys.exit(1)
        print(f"No output directory specified in yaml. Analyzing latest run: {output_dir}")
    else:
        output_dir = os.path.abspath(output_dir)

    csv_files = glob.glob(os.path.join(output_dir, "episodes_results_*.csv"))
    if not csv_files:
        print(f"Error: No episodes_results_*.csv found in {output_dir}.")
        sys.exit(1)

    dfs = [pd.read_csv(f) for f in csv_files]
    df_episodes = pd.concat(dfs, ignore_index=True)
    df_mean = df_episodes.groupby("Controller").mean().reset_index()
    df_std = df_episodes.groupby("Controller").std().reset_index().fillna(0.0)

    # Convert binary flags to percentages
    df_mean["Success"] = df_mean["Success"] * 100.0
    df_mean["Collision"] = df_mean["Collision"] * 100.0
    df_std["Success"] = df_std["Success"] * 100.0
    df_std["Collision"] = df_std["Collision"] * 100.0

    print("\n" + "=" * 215)
    print("📊 DECENTRALIZED MULTI-AGENT SAFETY SHIELD BENCHMARK COMPARATIVE RESULTS (Mean ± Std)")
    print("=" * 215)

    headers = [
        "Controller",
        "Success (%)",
        "Collision (%)",
        "Reached Dr",
        "Collided Dr",
        "Avg Steps",
        "Smoke Mean",
        "Smoke Q1",
        "Smoke Med",
        "Smoke Q3",
        "Smoke Max",
        "Min Sep(m)",
        "Smoothness",
        "Latency(ms)",
    ]
    
    # Print headers with appropriate padding for mean ± std format
    print(
        f"{headers[0]:<17} | {headers[1]:>14} | {headers[2]:>16} | {headers[3]:>13} | {headers[4]:>14} | "
        f"{headers[5]:>13} | {headers[6]:>14} | {headers[7]:>14} | {headers[8]:>14} | {headers[9]:>14} | "
        f"{headers[10]:>14} | {headers[11]:>14} | {headers[12]:>14} | {headers[13]:>16}"
    )
    print("-" * 215)

    for i in range(len(df_mean)):
        row = df_mean.iloc[i]
        std = df_std.iloc[i]
        
        print(
            f"{row['Controller']:<17} | "
            f"{row['Success']:>4.1f} ± {std['Success']:<5.1f} | "
            f"{row['Collision']:>6.1f} ± {std['Collision']:<5.1f} | "
            f"{row['Reached Drones']:>4.2f} ± {std['Reached Drones']:<4.2f} | "
            f"{row['Collided Drones']:>5.2f} ± {std['Collided Drones']:<4.2f} | "
            f"{row['Avg Steps']:>4.1f} ± {std['Avg Steps']:<4.1f} | "
            f"{row.get('Smoke Mean', 0.0):>5.4f} ± {std.get('Smoke Mean', 0.0):<4.4f} | "
            f"{row['Smoke Q1']:>5.4f} ± {std['Smoke Q1']:<4.4f} | "
            f"{row['Smoke Median']:>5.4f} ± {std['Smoke Median']:<4.4f} | "
            f"{row['Smoke Q3']:>5.4f} ± {std['Smoke Q3']:<4.4f} | "
            f"{row['Smoke Max']:>5.4f} ± {std['Smoke Max']:<4.4f} | "
            f"{row['Min Separation (m)']:>5.3f} ± {std['Min Separation (m)']:<4.3f} | "
            f"{row['Smoothness']:>5.2f} ± {std['Smoothness']:<4.2f} | "
            f"{row['Avg Latency (ms)']:>6.2f} ± {std['Avg Latency (ms)']:<4.2f}"
        )
    print("=" * 215)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(
        "Decentralized Multi-Agent Safety Shield Controllers Comparative Study",
        fontsize=16,
        fontweight="bold",
    )

    controllers = df_mean["Controller"].tolist()
    success_rates = df_mean["Success"].tolist()
    avg_steps = df_mean["Avg Steps"].tolist()
    smoke_max = df_mean["Smoke Max"].tolist()
    min_seps = df_mean["Min Separation (m)"].tolist()
    smoke_mean = df_mean.get("Smoke Mean", pd.Series([0.0]*len(df_mean))).tolist()
    smoothness = df_mean.get("Smoothness", pd.Series([0.0]*len(df_mean))).tolist()

    colors = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    ][:len(controllers)]

    # Success Rate Plot
    axes[0, 0].bar(controllers, success_rates, color=colors, alpha=0.8, edgecolor="black")
    axes[0, 0].set_title("Success Rate (higher is better)", fontsize=12, fontweight="bold")
    axes[0, 0].set_ylabel("Success Rate (%)")
    axes[0, 0].set_ylim(0, 105)
    axes[0, 0].grid(axis="y", alpha=0.3)
    axes[0, 0].tick_params(axis="x", rotation=15)

    # Avg Steps Plot
    axes[0, 1].bar(controllers, avg_steps, color=colors, alpha=0.8, edgecolor="black")
    axes[0, 1].set_title("Avg Steps to Goal (lower is better)", fontsize=12, fontweight="bold")
    axes[0, 1].set_ylabel("Steps")
    axes[0, 1].grid(axis="y", alpha=0.3)
    axes[0, 1].tick_params(axis="x", rotation=15)

    # Smoke Max Plot
    axes[0, 2].bar(controllers, smoke_max, color=colors, alpha=0.8, edgecolor="black")
    axes[0, 2].set_title("Smoke Max (lower is better)", fontsize=12, fontweight="bold")
    axes[0, 2].set_ylabel("Smoke Density")
    axes[0, 2].grid(axis="y", alpha=0.3)
    axes[0, 2].tick_params(axis="x", rotation=15)

    # Min Separation Plot
    axes[1, 0].bar(controllers, min_seps, color=colors, alpha=0.8, edgecolor="black")
    axes[1, 0].set_title("Min Inter-Agent Separation (higher is better)", fontsize=12, fontweight="bold")
    axes[1, 0].set_ylabel("Separation Distance (meters)")
    axes[1, 0].axhline(y=0.8, color="r", linestyle="--", linewidth=1.5, label="Collision Limit (0.8m)")
    axes[1, 0].legend()
    axes[1, 0].grid(axis="y", alpha=0.3)
    axes[1, 0].tick_params(axis="x", rotation=15)

    # Smoke Mean Plot
    axes[1, 1].bar(controllers, smoke_mean, color=colors, alpha=0.8, edgecolor="black")
    axes[1, 1].set_title("Smoke Mean (lower is better)", fontsize=12, fontweight="bold")
    axes[1, 1].set_ylabel("Mean Smoke Density")
    axes[1, 1].grid(axis="y", alpha=0.3)
    axes[1, 1].tick_params(axis="x", rotation=15)

    # Smoothness Plot
    axes[1, 2].bar(controllers, smoothness, color=colors, alpha=0.8, edgecolor="black")
    axes[1, 2].set_title("Smoothness (higher is better)", fontsize=12, fontweight="bold")
    axes[1, 2].set_ylabel("Smoothness Metric")
    axes[1, 2].grid(axis="y", alpha=0.3)
    axes[1, 2].tick_params(axis="x", rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot_path = os.path.join(output_dir, "benchmark_results_plot.png")
    plt.savefig(plot_path, dpi=300)
    print(f"Saved comparative study chart to '{plot_path}'.")


if __name__ == "__main__":
    main()

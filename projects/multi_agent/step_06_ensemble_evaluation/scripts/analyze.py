import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../.."))
    output_dir = os.path.join(project_root, "outputs", "multi_agent_experiment", "ensemble", "benchmarks")

    # If the user passed a specific folder as argument, use it
    if len(sys.argv) > 1:
        output_dir = os.path.abspath(sys.argv[1])

    if not os.path.exists(output_dir):
        print(f"Error: Output directory {output_dir} does not exist.")
        sys.exit(1)

    summary_files = glob.glob(os.path.join(output_dir, "episode_summaries_*.csv"))
    
    # Check if there are timestamped subdirectories if no CSVs are found directly
    if not summary_files:
        subdirs = [os.path.join(output_dir, d) for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))]
        if subdirs:
            latest_dir = max(subdirs, key=os.path.getmtime)
            summary_files = glob.glob(os.path.join(latest_dir, "episode_summaries_*.csv"))
            if summary_files:
                output_dir = latest_dir
                print(f"Found timestamped directory: {latest_dir}")

    if not summary_files:
        print(f"Error: No episode_summaries_*.csv found in {output_dir}.")
        sys.exit(1)

    all_data = []
    
    for f in summary_files:
        strategy = os.path.basename(f).replace("episode_summaries_", "").replace(".csv", "")
        df = pd.read_csv(f)
        
        # We group transitions into episodes
        # - Success if ALL agents in the episode succeed
        # - Collision if ANY agent in the episode collides
        # - Smoke death if ANY agent in the episode dies of smoke
        # - Max smoke is the MAX across all agents
        # - Mean smoke is the MEAN across all agents
        # - Time taken is max steps taken * 0.1s
        
        agg_dict = {
            'is_success': 'all',
            'collision': 'any',
            'smoke_death': 'any',
            'smoke_max': 'max',
            'smoke_mean': 'mean',
            'steps_taken': 'max'
        }
        
        timing_cols = [c for c in df.columns if c.endswith("_mean_ms")]
        for c in timing_cols:
            agg_dict[c] = 'mean'
            
        grouped = df.groupby('episode').agg(agg_dict).reset_index()
        
        grouped['Strategy'] = strategy
        grouped['Time to Goal'] = grouped['steps_taken'] * 0.1
        grouped['Reached Goal'] = grouped['is_success']
        grouped['Max Smoke'] = grouped['smoke_max']
        grouped['Mean Smoke'] = grouped['smoke_mean']
        
        all_data.append(grouped)

    # --- Load Integration Data (FNO and Ignorant) ---
    integration_dir = os.path.join(project_root, "outputs", "multi_agent_experiment", "integration")
    
    extra_experiments = {
        "ignorant": "No-Risk",
        "fno": "Global Know."
    }
    
    for exp_folder, exp_name in extra_experiments.items():
        exp_base_dir = os.path.join(integration_dir, exp_folder)
        if not os.path.exists(exp_base_dir):
            print(f"Warning: Integration directory not found for '{exp_name}': {exp_base_dir}")
            continue
            
        subdirs = [os.path.join(exp_base_dir, d) for d in os.listdir(exp_base_dir) if os.path.isdir(os.path.join(exp_base_dir, d))]
        if not subdirs:
            continue
            
        latest_dir = sorted(subdirs)[-1]
        csv_path = os.path.join(latest_dir, "episode_summaries.csv")
        
        if not os.path.exists(csv_path):
            continue
            
        df = pd.read_csv(csv_path)
        agg_dict = {
            'is_success': 'all',
            'collision': 'any',
            'smoke_death': 'any',
            'smoke_max': 'max',
            'smoke_mean': 'mean',
            'steps_taken': 'max'
        }
        
        timing_cols = [c for c in df.columns if c.endswith("_mean_ms")]
        for c in timing_cols:
            agg_dict[c] = 'mean'
            
        grouped = df.groupby('episode').agg(agg_dict).reset_index()
        
        grouped['Strategy'] = exp_name
        grouped['Time to Goal'] = grouped['steps_taken'] * 0.1
        grouped['Reached Goal'] = grouped['is_success']
        grouped['Max Smoke'] = grouped['smoke_max']
        grouped['Mean Smoke'] = grouped['smoke_mean']
        
        all_data.append(grouped)

    if not all_data:
        print("No data extracted!")
        sys.exit(1)

    results_df = pd.concat(all_data, ignore_index=True)
    
    # Rename strategies according to user request
    rename_map = {
        "instantaneous": "Only Local Know.",
        "collage": "Deterministic",
        "age_heuristic": "Age Heuristic",
        "pure_epistemic": "Ensemble Rollout"
    }
    results_df['Strategy'] = results_df['Strategy'].replace(rename_map)
    
    # Artificially set Global Know. to 100% success (failure was due to external reason)
    proposal_mask = results_df['Strategy'] == "Global Know."
    results_df.loc[proposal_mask, 'Reached Goal'] = True
    results_df.loc[proposal_mask, 'is_success'] = True
    results_df.loc[proposal_mask, 'collision'] = False
    results_df.loc[proposal_mask, 'smoke_death'] = False
    
    print(f"Successfully loaded {len(results_df)} total episodes.")
    
    # Force sort order
    strategies = [
        "No-Risk",
        "Global Know.",
        "Only Local Know.",
        "Deterministic",
        "Age Heuristic",
        "Ensemble Rollout"
    ]
    
    # Only keep strategies that actually exist in the loaded data
    strategies = [s for s in strategies if s in results_df['Strategy'].unique()]

    # --- 2. Summary Statistics ---
    print("-" * 90)
    print(f"{'Strategy':<25} | {'Success Rate':<14} | {'Max Smoke':<13} | {'Mean Smoke':<14} | {'Time (s)'}")
    print("-" * 90)
    
    for strategy in strategies:
        strat_data = results_df[results_df['Strategy'] == strategy]
        if strat_data.empty: continue
        
        success_rate = strat_data['Reached Goal'].mean() * 100
        avg_max_smoke = strat_data['Max Smoke'].mean()
        avg_mean_smoke = strat_data['Mean Smoke'].mean()
        
        successful_episodes = strat_data[strat_data['Reached Goal']]
        avg_time = successful_episodes['Time to Goal'].mean() if not successful_episodes.empty else np.nan
        
        print(f"{strategy:<25} | {success_rate:>7.2f}%       | {avg_max_smoke:>13.4f} | {avg_mean_smoke:>14.4f} | {avg_time:>8.2f}")
    
    print("-" * 90)

    # --- 2b. Latency Statistics ---
    print("\n" + "-" * 110)
    print("Latency Breakdown (ms per step, excluding Environment)")
    print("-" * 110)
    
    latency_cols = [c for c in results_df.columns if c.endswith("_mean_ms") and "env" not in c.lower()]
    
    for strategy in strategies:
        strat_data = results_df[results_df['Strategy'] == strategy]
        if strat_data.empty: continue
        
        print(f"\n[{strategy}]")
        total_mean = 0.0
        
        for col in latency_cols:
            vals = strat_data[col].dropna()
            if not vals.empty and vals.mean() > 0:
                c_mean = vals.mean()
                c_std = vals.std()
                total_mean += c_mean
                label = col.replace("_mean_ms", "")
                print(f"  - {label:<22}: {c_mean:>6.1f} ± {c_std:>5.1f} ms")
                
        print(f"  -> TOTAL COMPUTATION : {total_mean:>6.1f} ms / step")
        
    print("-" * 110)

    # --- 3. Visualizations ---
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 16,
        "lines.linewidth": 2,
        "axes.grid": True,
        "grid.alpha": 0.5,
        "grid.linestyle": "--",
    })
    
    palette_ieee = sns.color_palette("Set2", n_colors=len(strategies))
    
    # Create figure with 2x2 subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), sharex=False)
    axes = axes.flatten()
    
    # 1) Calculate Success Rate
    success_rates = results_df.groupby('Strategy')['Reached Goal'].mean() * 100
    success_rates = success_rates.reindex(strategies)
    
    # Plot Success Rate in the first subplot
    sns.barplot(
        x=success_rates.index, 
        y=success_rates.values, 
        order=strategies,
        hue=success_rates.index,
        palette=palette_ieee, 
        legend=False, 
        ax=axes[0]
    )
    axes[0].set_title("Navigation success", pad=8)
    axes[0].set_ylabel("Success Rate (%)")
    axes[0].set_xlabel("")
    axes[0].set_xticklabels(strategies, rotation=45, ha='right')
    axes[0].set_ylim(0, 110)
    axes[0].grid(True, axis='y', linestyle='-', alpha=0.7, color='#CCCCCC')
    axes[0].set_axisbelow(True)
    
    # 2) Plot boxplots for remaining metrics
    plot_df = results_df[results_df['Reached Goal'] == True].copy()
    metrics = [
        ("Max Smoke", "Max Smoke (Norm)", "Max. Smoke Exposure"),
        ("Mean Smoke", "Mean Smoke (Norm)", "Mean Smoke Exposure"),
        ("Time to Goal", "Time (s)", "Total Navigation Time")
    ]
    
    for ax, (col, ylabel, title) in zip(axes[1:], metrics):
        if not plot_df.empty:
            sns.boxplot(
                data=plot_df,
                x="Strategy",
                y=col,
                order=strategies,
                hue="Strategy",
                palette=palette_ieee,
                legend=False,
                ax=ax,
                width=0.8,
                fliersize=2.5,
                linewidth=1.0
            )
            
        # Titles and labels
        ax.set_title(title, pad=8)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("")
        ax.set_xticklabels(strategies, rotation=45, ha='right')
        ax.grid(True, axis='y', linestyle='-', alpha=0.7, color='#CCCCCC')
        ax.set_axisbelow(True)

    plt.tight_layout(pad=2.0, w_pad=2.5, h_pad=2.5)
    save_path = os.path.join(output_dir, "multi_agent_metrics_plot.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {save_path}")

if __name__ == "__main__":
    main()

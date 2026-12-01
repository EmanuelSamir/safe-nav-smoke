import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import io
import imageio.v2 as imageio

class Dashboard:
    def __init__(self, num_agents, x_size, y_size, half_width):
        self.num_agents = num_agents
        self.x_size = x_size
        self.y_size = y_size
        self.half_width = half_width
        
        self.fig, self.axes = plt.subplots(1, 3, figsize=(18, 6))
        self.fig.suptitle("FNO Multi-Agent Persistent Prediction Dashboard", fontsize=14, fontweight="bold")
        self.extent = [0, x_size, 0, y_size]
        self.colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        
        self.im_gt = None
        self.gif_frames = []

    def update(self, t, gt_smoke_map, cost_map, std_epistemic_vis, in_fov, obs, goal_locations, agent_paths, controller=None):
        for ax in self.axes:
            ax.cla()
            ax.set_xlim(self.extent[0], self.extent[1])
            ax.set_ylim(self.extent[2], self.extent[3])
            
        # 1. Ground Truth
        ax0 = self.axes[0]
        sc0 = ax0.imshow(gt_smoke_map, origin="lower", extent=self.extent, cmap="gray", vmin=0.0, vmax=1.0)
        ax0.set_title(f"Ground Truth + Drones (Step {t})")
        ax0.set_xlabel("X (m)")
        ax0.set_ylabel("Y (m)")


        for i in range(self.num_agents):
            agent_key = f"agent_{i}"
            goal = goal_locations[i]
            
            # Goal and Path only on ax0 for clarity
            ax0.scatter(goal[0], goal[1], color=self.colors[i % len(self.colors)], marker="*", s=150, zorder=5)
            path_pts = np.array(agent_paths[agent_key])
            if len(path_pts) > 0:
                ax0.plot(path_pts[:, 0], path_pts[:, 1], color=self.colors[i % len(self.colors)], linewidth=1.5, alpha=0.8)
            
            # Draw drone position and FOV on all 3 axes
            for ax in self.axes:
                if agent_key in obs:
                    pos = obs[agent_key]["location"]
                    ax.scatter(pos[0], pos[1], color=self.colors[i % len(self.colors)], s=80, edgecolors='black', zorder=6)
                    
                    rect = plt.Rectangle((pos[0] - self.half_width, pos[1] - self.half_width), 2 * self.half_width, 2 * self.half_width, fill=False, edgecolor=self.colors[i % len(self.colors)], linestyle="-", linewidth=2.0, alpha=0.9)
                    ax.add_patch(rect)
                elif len(path_pts) > 0:
                    pos = path_pts[-1]
                    ax.scatter(pos[0], pos[1], color=self.colors[i % len(self.colors)], s=80, edgecolors='gray', zorder=6)
        # 2. Risk Cost Map
        ax1 = self.axes[1]
        sc1 = ax1.imshow(cost_map, origin="lower", extent=self.extent, cmap="hot", vmin=0.0, vmax=1.0)
        ax1.set_title("Risk Cost Map (Next Step)")
        ax1.set_xlabel("X (m)")
        ax1.set_ylabel("Y (m)")
        
        # 3. Epistemic Uncertainty
        ax2 = self.axes[2]
        epistemic_masked = np.where(in_fov, 0.0, std_epistemic_vis)
        sc2 = ax2.imshow(epistemic_masked, origin="lower", extent=self.extent, cmap="coolwarm", vmin=0.0, vmax=0.5)
        ax2.set_title("Epistemic Uncertainty")
        ax2.set_xlabel("X (m)")
        ax2.set_ylabel("Y (m)")
        
        if controller is not None and hasattr(controller, "visualize_rollouts"):
            for ax in self.axes:
                controller.visualize_rollouts(ax, sample_stride=1)
                for line in ax.lines:
                    line.set_zorder(3)
        
        if self.im_gt is None:
            self.fig.colorbar(sc0, ax=ax0, fraction=0.046, pad=0.04)
            self.fig.colorbar(sc1, ax=ax1, fraction=0.046, pad=0.04)
            self.fig.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.04)
            self.im_gt = sc0
            plt.tight_layout()
        
        buf = io.BytesIO()
        self.fig.savefig(buf, format="png")
        buf.seek(0)
        self.gif_frames.append(imageio.imread(buf))

    def save(self, gif_path):
        if len(self.gif_frames) > 0:
            # Repeat the last frame a few times so the end of the episode is clear in the GIF
            for _ in range(5):
                self.gif_frames.append(self.gif_frames[-1])
            print(f"Saving visualization GIF to {gif_path}...")
            imageio.mimsave(gif_path, self.gif_frames, fps=5, loop=0)
            print("GIF saved.")
            self.gif_frames.clear()  # Clear frames for the next episode

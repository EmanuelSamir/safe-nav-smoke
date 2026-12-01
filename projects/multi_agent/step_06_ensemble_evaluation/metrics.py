import os
import csv
import logging
from dataclasses import dataclass
import numpy as np

logger = logging.getLogger("ensemble_metrics")

@dataclass
class EpisodeMetrics:
    strategy_name: str
    episode_idx: int
    success: bool
    steps: int
    smoke_mean: float
    smoke_max: float
    smoke_accumulated: float
    
    def to_dict(self):
        return {
            "Strategy": self.strategy_name,
            "Episode": self.episode_idx,
            "Success": int(self.success),
            "Steps": self.steps,
            "Smoke Mean": self.smoke_mean,
            "Smoke Max": self.smoke_max,
            "Smoke Accumulated": self.smoke_accumulated,
        }

class BenchmarkTracker:
    def __init__(self, output_dir: str, strategy_name: str):
        self.output_dir = output_dir
        self.strategy_name = strategy_name
        os.makedirs(self.output_dir, exist_ok=True)
        self.csv_file = os.path.join(self.output_dir, f"benchmark_{self.strategy_name}.csv")
        self.headers = list(EpisodeMetrics.__annotations__.keys())
        
        self._initialize_csv()
        
    def _initialize_csv(self):
        dummy = EpisodeMetrics("", 0, False, 0, 0.0, 0.0, 0.0).to_dict()
        self.headers = list(dummy.keys())
        
        if not os.path.exists(self.csv_file):
            with open(self.csv_file, mode="w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.headers)
                writer.writeheader()
                
    def record_episode(self, metrics: EpisodeMetrics):
        with open(self.csv_file, mode="a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self.headers)
            writer.writerow(metrics.to_dict())
        logger.debug(f"Saved episode {metrics.episode_idx} for strategy {metrics.strategy_name}")

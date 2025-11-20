# core/formalization/rl/exp.py
import torch
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from collections import deque
import random
from dataclasses import dataclass


@dataclass
class StepExp:
    state: np.ndarray
    action: int
    log_prob: float
    value: float
    reward: float
    done: bool
    mask: np.ndarray
    reward_components: Optional[Dict[str, float]] = None


@dataclass
class TrajectoryBatch:
    states: torch.Tensor
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    returns: torch.Tensor
    masks: torch.Tensor


class ExpBuffer:

    def __init__(self, capacity: int = 10000):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.trajectories = []

    def add_exp(self, exp: StepExp):
        self.buffer.append(exp)

    def get_size(self):
        return len(self.buffer)
    
    def add_trajectory(self, trajectory: List[StepExp]):
        self.trajectories.append(trajectory)
        if len(self.trajectories) > self.capacity // 10:
            self.trajectories.pop(0)

    def compute_gae(
        self, 
        trajectory: List[StepExp], 
        discount_factor: float = 0.99, 
        gae_lambda: float = 0.95
    ) -> Tuple[List[float], List[float]]:
        
        if not trajectory:
            return [], []
        
        advantages = []
        returns = []
        gae = 0
        
        for i in reversed(range(len(trajectory))):
            exp = trajectory[i]
            
            if i == len(trajectory) - 1:
                next_value = 0.0
            else:
                next_exp = trajectory[i + 1]
                next_value = next_exp.value
            
            delta = exp.reward + discount_factor * next_value * (1 - int(exp.done)) - exp.value
            gae = delta + discount_factor * gae_lambda * (1 - int(exp.done)) * gae
            
            advantages.insert(0, gae)
            returns.insert(0, gae + exp.value)
        
        return advantages, returns
    
    def get_training_batch(self, batch_size: int) -> Optional[TrajectoryBatch]:
        if len(self.trajectories) == 0:
            return None
        
        all_experiences = []
        all_advantages = []
        all_returns = []
        
        for trajectory in self.trajectories:
            advantages, returns = self.compute_gae(trajectory)
            all_experiences.extend(trajectory)
            all_advantages.extend(advantages)
            all_returns.extend(returns)
        
        if len(all_experiences) < batch_size:
            return None
        
        indices = random.sample(range(len(all_experiences)), min(batch_size, len(all_experiences)))
        
        states = []
        actions = []
        old_log_probs = []
        advantages_batch = []
        returns_batch = []
        masks = []
        
        for idx in indices:
            exp: StepExp = all_experiences[idx]
            
            states.append(exp.state)
            actions.append(exp.action)
            old_log_probs.append(exp.log_prob)
            advantages_batch.append(all_advantages[idx])
            returns_batch.append(all_returns[idx])
            masks.append(exp.mask)
        
        batch = TrajectoryBatch(
            states=torch.FloatTensor(np.array(states)),
            actions=torch.LongTensor(actions),
            old_log_probs=torch.FloatTensor(old_log_probs),
            advantages=torch.FloatTensor(advantages_batch),
            returns=torch.FloatTensor(returns_batch),
            masks=torch.FloatTensor(np.array(masks)),
        )
        
        return batch
    
    def clear(self):
        self.buffer.clear()
        self.trajectories.clear()
    
    def get_statistics(self) -> Dict[str, float]:
        if not self.trajectories:
            return {}
        
        all_rewards = []
        all_lengths = []
        
        for trajectory in self.trajectories:
            trajectory_reward = sum(exp.reward for exp in trajectory)
            all_rewards.append(trajectory_reward)
            all_lengths.append(len(trajectory))
        
        return {
            'num_trajectories': len(self.trajectories),
            'avg_trajectory_length': np.mean(all_lengths),
            'avg_trajectory_reward': np.mean(all_rewards),
            'max_trajectory_reward': np.max(all_rewards),
            'min_trajectory_reward': np.min(all_rewards),
        }
    
    def get_reward_analysis(self) -> Dict[str, Any]:
        if not self.trajectories:
            return {}
        
        component_stats = {
            'rs': [], 're': [], 'rh': [], 'rd': []
        }
        
        for trajectory in self.trajectories:
            for exp in trajectory:
                if exp.reward_components:
                    for key in component_stats:
                        component_stats[key].append(exp.reward_components.get(key, 0.0))
        
        return {
            key: {
                'mean': np.mean(values) if values else 0.0,
                'std': np.std(values) if values else 0.0,
                'sum': np.sum(values) if values else 0.0,
            }
            for key, values in component_stats.items()
        }

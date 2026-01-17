import gymnasium as gym
import matplotlib.pyplot as plt
from algorithms import QLearning, Sarsa
from utils import render_single_Q, evaluate_Q
import random
import numpy as np


class FrozenLakeRewardWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
    
    def step(self, action):
        obs, reward, terminated, turcated, info =  super().step(action)
        reward = -1.0 if terminated and not reward else reward # set reward to -1 when falling into a hole
        reward = 2.0 if reward == 1.0 else reward # set reward to 2 when reach the goal
        reward = -0.3 if reward == 0.0 else reward # add a -0.03 penalty each step
        return obs, reward, terminated, turcated, info

def smooth(data:np.ndarray, window_size=70):
    return np.convolve(data, np.ones(window_size, dtype=int), 'valid') / window_size

# Feel free to run your own debug code in main!
def main():
    num_episodes = 7000
    seed = 0
    
    #######=========================######
    # Do NOT modify
    map_name = "4x4"
    def make_env(is_render=False):
        return FrozenLakeRewardWrapper(
            gym.make('FrozenLake-v1', 
                     desc=None, map_name=map_name, is_slippery=True, render_mode="human" if is_render else None))
    env, render_env = make_env(), make_env(is_render=True)
    #######=========================######

    lr = 0.1
    # q_learning
    Q1, Q_rewards1 = QLearning(env, num_episodes, lr=lr)
    # sarsa
    Q2, Q_rewards2 = Sarsa(env, num_episodes, lr=lr)
    
    render_single_Q(render_env, Q1)
    render_single_Q(render_env, Q2)
    
    evaluate_Q(env, Q1, 200)
    print([int(np.argmax(i)) for i in Q1])
    
    evaluate_Q(env, Q2, 200)
    print([int(np.argmax(i)) for i in Q2])
    
    Q_rewards1  = smooth(Q_rewards1)
    Q_rewards2  = smooth(Q_rewards2)
    
    plt.plot(range(len(Q_rewards1)), Q_rewards1)

    # Plot the learning curves of two methods
    # plt.plot(range(len(Q_rewards1)), Q_rewards1, alpha=0.7)
    # plt.plot(range(len(Q_rewards2)), Q_rewards2, alpha=0.7)

    # lrs = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    # lrs = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01]
    # smooth_window = 70

    # fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=False, sharey=False)
    # axes = axes.flatten()

    # for idx, lr in enumerate(lrs):
    #     ax = axes[idx]

    #     env_q = make_env()
    #     env_q.reset(seed=seed)
    #     np.random.seed(seed)
    #     random.seed(seed)
    #     Q1, Q_rewards1 = QLearning(env_q, num_episodes, lr=lr)

    #     env_s = make_env()
    #     env_s.reset(seed=seed)
    #     np.random.seed(seed)
    #     random.seed(seed)
    #     Q2, Q_rewards2 = Sarsa(env_s, num_episodes, lr=lr)

    #     if num_episodes > smooth_window:
    #         Q_rewards1 = smooth(Q_rewards1, window_size=smooth_window)
    #         Q_rewards2 = smooth(Q_rewards2, window_size=smooth_window)

    #     ax.plot(range(len(Q_rewards1)), Q_rewards1, label="Q-learning", alpha=0.85)
    #     ax.plot(range(len(Q_rewards2)), Q_rewards2, label="SARSA", alpha=0.85)
    #     ax.set_title(f"lr = {lr}")
    #     ax.set_xlabel("Episode")
    #     ax.set_ylabel("Smoothed Reward" if num_episodes > smooth_window else "Reward")
    #     ax.grid(True, alpha=0.25)
    #     ax.legend(fontsize=9)

    # fig.suptitle("FrozenLake-v1: Q-learning vs SARSA under different learning rates", fontsize=14)
    # plt.tight_layout()
    # plt.show()


if __name__ == '__main__':
    main()

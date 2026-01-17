import gymnasium as gym
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from torch.distributions import Categorical
import torch.nn as nn
import numpy as np
import random
from pathlib import Path

# see https://gymnasium.farama.org/environments/classic_control/cart_pole/
# understand environment, state, action and other definitions first before your dive in.

ENV_NAME = 'CartPole-v1'

# Hyper Parameters
# Following params work well if your implement Policy Gradient correctly.
# You can also change these params.
EPISODE = 3000  # total training episodes
STEP = 5000  # step limitation in an episode
EVAL_EVERY = 10  # evaluation interval
TEST_NUM = 5  # number of tests every evaluation
GAMMA = 0.95  # discount factor
LEARNING_RATE = 3e-3  # learning rate for mlp and ac


# A simple mlp implemented by PyTorch #
# it receives (N, D_in) shaped torch arrays, where N: the batch size, D_in: input state dimension
# and outputs the possibility distribution for each action and each sample, shaped (N, D_out)
# e.g. 
# state = torch.randn(10, 4)
# outputs = mlp(state)  #  output shape is (10, 2) in CartPole-v0 Game
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.layer2(x)
        return x


class AC(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_pi = nn.Linear(hidden_dim, output_dim)
        self.fc_v = nn.Linear(hidden_dim, 1)

    def pi(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc_pi(x)
        return x

    def v(self, x):
        x = F.relu(self.fc1(x))
        v = self.fc_v(x)
        return v


class REINFORCE:
    def __init__(self, env):
        # init parameters
        self.time_step = 0
        self.state_dim = env.observation_space.shape[0]
        self.action_dim = env.action_space.n
        self.states, self.actions, self.action_probs, self.rewards = [], [], [], []
        self.last_state = None
        self.net = MLP(input_dim=self.state_dim, output_dim=self.action_dim)
        self.optim = torch.optim.Adam(self.net.parameters(), lr=LEARNING_RATE)

    def predict(self, observation, deterministic=False):
        observation = torch.FloatTensor(observation).unsqueeze(0)
        action_score = self.net(observation)
        probs = F.softmax(action_score, dim=1)
        m = Categorical(probs)
        if deterministic:
            action = torch.argmax(probs, dim=1)
        else:
            action = m.sample()
        return action, probs

    def store_transition(self, s, a, p, r):
        self.states.append(s)
        self.actions.append(a)
        self.action_probs.append(p)
        self.rewards.append(r)

    def learn(self):
        # Please make sure all variables used to calculate loss are of type torch.Tensor, or autograd may not work properly.
        # You need to calculate the loss of each step of the episode and store them in '''loss'''.
        # The variables you should use are: self.rewards, self.action_probs, self.actions.
        # self.rewards=[R_1, R_2, ...,R_T], self.actions=[A_0, A_1, ...,A_(T-1)]
        # self.action_probs corresponds to the probability of different actions of each timestep, see predict() for details

        loss = []
        # -------------------------------
        # Your code goes here
        # TODO Calculate the loss of each step of the episode and store them in '''loss'''

        # Compute discounted returns G_t
        G = 0.0
        returns = []
        for r in reversed(self.rewards):
            G = float(r) + GAMMA * G
            returns.append(G)
        returns.reverse()
        returns = torch.tensor(returns, dtype=torch.float32)

        # normalize returns within this episode
        if returns.numel() > 1:
            returns = (returns - returns.mean()) / (returns.std(unbiased=False) + 1e-8)

        # Get log pi(a_t|s_t) from stored action probabilities
        # action_probs: list of (1, action_dim) tensors -> (T, action_dim)
        action_probs = torch.cat(self.action_probs, dim=0)

        # actions: list of (1,) tensors -> (T, 1)
        actions = torch.cat(self.actions, dim=0).long().view(-1, 1)

        chosen_probs = action_probs.gather(1, actions).squeeze(1)  # (T,)
        log_probs = torch.log(chosen_probs + 1e-10)

        # REINFORCE loss:  - E[ log pi(a_t|s_t) * G_t ]
        # Store per-step loss scalars in the provided list.
        for t in range(log_probs.shape[0]):
            loss.append(-(log_probs[t] * returns[t]))

        # -------------------------------

        # code for autograd and back propagation
        self.optim.zero_grad()
        loss = torch.stack(loss).sum()
        loss.backward()
        self.optim.step()

        self.states, self.actions, self.action_probs, self.rewards = [], [], [], []
        return loss.item()


class TDActorCritic(REINFORCE):
    def __init__(self, env):
        super().__init__(env)
        self.ac = AC(input_dim=self.state_dim, output_dim=self.action_dim)
        # override
        self.net = self.ac.pi
        self.done = None
        self.optim = torch.optim.Adam(self.ac.parameters(), lr=LEARNING_RATE)

    def make_batch(self):
        done_lst = [1.0 if i != len(self.states) - 1 else 0.0 for i in range(len(self.states))]

        self.last_state = torch.tensor(self.last_state, dtype=torch.float).reshape(1, -1)
        self.states = torch.tensor(np.array(self.states), dtype=torch.float)
        self.done = torch.tensor(done_lst, dtype=torch.float).reshape(-1, 1)
        self.actions = torch.tensor(self.actions, dtype=torch.int64).reshape(-1, 1)
        self.action_probs = torch.cat(self.action_probs)
        self.states_prime = torch.cat((self.states[1:], self.last_state))
        self.rewards = torch.tensor(self.rewards, dtype=torch.float).reshape(-1, 1) / 100.0

    def learn(self):
        # Please make sure all variables are of type torch.Tensor, or autograd may not work properly.
        # You only need to calculate the policy loss.
        # The variables you should use are: self.rewards, self.action_probs, self.actions, self.states_prime, self.states.
        # self.states=[S_0, S_1, ...,S_(T-1)], self.states_prime=[S_1, S_2, ...,S_T], self.done=[1, 1, ..., 1, 0]
        # Invoking self.ac.v(self.states) gives you [v(S_0), v(S_1), ..., v(S_(T-1))]
        # For the final timestep T, delta_T = R_T - v(S_(T-1)), v(S_T) = 0
        # You need to use .detach() to stop delta's gradient in calculating policy_loss, see value_loss for an example

        policy_loss = None
        td_target = None
        delta = None
        self.make_batch()
        # -------------------------------
        # Your code goes here
        # TODO Calculate policy_loss

        # Critic: compute TD target and TD error (advantage estimate)
        v_s = self.ac.v(self.states)  # (T, 1)
        v_sp = self.ac.v(self.states_prime)  # (T, 1)
        td_target = self.rewards + GAMMA * v_sp * self.done
        delta = td_target - v_s

        # Actor: maximize log pi(a|s) weighted by advantage (stop grad through delta)
        chosen_probs = self.action_probs.gather(1, self.actions)  # (T, 1)
        log_probs = torch.log(chosen_probs + 1e-10)
        policy_loss = -(log_probs * delta.detach())
        
        # -------------------------------

        # compute value loss and total loss
        # td_target is used as a scalar here, and is detached to stop gradient
        value_loss = F.smooth_l1_loss(self.ac.v(self.states), td_target.detach())
        loss = policy_loss + value_loss

        # code for autograd and back propagation
        self.optim.zero_grad()
        loss = loss.mean()
        loss.backward()
        self.optim.step()

        self.states, self.actions, self.action_probs, self.rewards = [], [], [], []
        return loss.item()



def main():
    seeds = [0, 21, 42]

    # Save plots under Homework/HW4/pic/policy_gradient
    hw4_dir = Path(__file__).resolve().parents[2]
    out_dir = hw4_dir / "pic" / "policy_gradient"
    out_dir.mkdir(parents=True, exist_ok=True)

    def set_global_seed(seed: int) -> None:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

    def train_one(agent_cls, seed: int, model_name: str):
        set_global_seed(seed)
        rng = np.random.default_rng(seed)

        train_env = gym.make(ENV_NAME)
        eval_env = gym.make(ENV_NAME)
        agent = agent_cls(train_env)

        losses = []
        eval_episodes = []
        eval_rewards = []

        for episode in range(EPISODE):
            state, _ = train_env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            agent.last_state = state

            done = False
            for _ in range(STEP):
                action, probs = agent.predict(state)
                next_state, reward, terminated, truncated, _ = train_env.step(action.item())
                done = terminated or truncated
                agent.store_transition(state, action, probs, reward)
                state = next_state
                if done:
                    break

            # If STEP limit is reached, still perform one update with collected trajectory
            loss = agent.learn()
            losses.append(loss)

            if episode % EVAL_EVERY == 0:
                total_reward = 0.0
                for _ in range(TEST_NUM):
                    state, _ = eval_env.reset(seed=int(rng.integers(0, 2**31 - 1)))
                    for _ in range(STEP):
                        action, _ = agent.predict(state, deterministic=True)
                        next_state, reward, terminated, truncated, _ = eval_env.step(action.item())
                        total_reward += float(reward)
                        state = next_state
                        if terminated or truncated:
                            break

                avg_reward = total_reward / TEST_NUM
                eval_episodes.append(episode)
                eval_rewards.append(avg_reward)
                print(f"[{model_name}] seed={seed} episode={episode} eval_avg_reward={avg_reward:.1f}")

        train_env.close()
        eval_env.close()
        return losses, eval_episodes, eval_rewards

    def plot_three_seeds(model_name: str, ylabel: str, series_by_seed: dict, x_by_seed: dict, filename: str):
        plt.figure(figsize=(9, 5))
        for seed in seeds:
            x = x_by_seed[seed]
            y = series_by_seed[seed]
            plt.plot(x, y, label=f"seed={seed}")
        plt.title(f"{model_name} - {ylabel}")
        plt.xlabel("episode")
        plt.ylabel(ylabel)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / filename, dpi=200)
        plt.close()

    experiments = [
        ("REINFORCE", REINFORCE),
        ("TDActorCritic", TDActorCritic),
    ]

    for model_name, agent_cls in experiments:
        loss_by_seed = {}
        eval_reward_by_seed = {}
        loss_x_by_seed = {}
        eval_x_by_seed = {}

        for seed in seeds:
            losses, eval_episodes, eval_rewards = train_one(agent_cls, seed, model_name)
            loss_by_seed[seed] = losses
            loss_x_by_seed[seed] = list(range(len(losses)))
            eval_reward_by_seed[seed] = eval_rewards
            eval_x_by_seed[seed] = eval_episodes

        plot_three_seeds(
            model_name=model_name,
            ylabel="loss",
            series_by_seed=loss_by_seed,
            x_by_seed=loss_x_by_seed,
            filename=f"{model_name}_loss_seeds.png",
        )
        plot_three_seeds(
            model_name=model_name,
            ylabel="avg_eval_reward",
            series_by_seed=eval_reward_by_seed,
            x_by_seed=eval_x_by_seed,
            filename=f"{model_name}_reward_seeds.png",
        )

    print(f"Saved 4 plots to: {out_dir}")


if __name__ == '__main__':
    main()

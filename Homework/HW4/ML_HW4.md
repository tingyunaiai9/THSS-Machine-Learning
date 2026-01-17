# 作业4: 强化学习

> 李天笑  软件33  2023012175  tx-li23@mails.tsinghua.edu.cn

## 2 Bellman Equation

<img src="./pic/2_0.png" style="zoom: 50%;" />

### 2.1

<img src="./pic/2_1.png" style="zoom:50%;" />

* 状态价值函数 $V^{\pi}(s)$ ：遵循策略 $\pi$，从状态 $s$ 开始所能获得的期望回报
  $$
  V^{\pi}(s) = \mathbb{E}_{\pi}[G_t | S_t=s]
  $$

* 其中回报函数 $G_t$ ：刻画 $t$ 时刻之后，未来所可能获得的奖励
  $$
  G_{t} = R_{t+1} + \gamma R_{t+2} + \dots = \sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1}
  $$

### 2.2

<img src="./pic/2_2.png" style="zoom:50%;" />
$$
V^{\pi}(s) = \mathbb{E}_{\pi}[R_{t+1} + \gamma V^{\pi}(S_{t+1}) | S_t = s]
$$

$$
V^{\pi}(s) = \sum_{a \in \mathcal{A}} \pi(a|s) \left( \mathcal{R}_s^a + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a V^{\pi}(s') \right)
$$

### 2.3

<img src="./pic/2_3.png" style="zoom:50%;" />

$$
V_1^{\pi_0}(A) 
&=& \sum_{a \in \mathcal{A}} \pi_0(a|A) \left( \mathcal{R}_A^a + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{As'}^a V_0^{\pi_0}(s') \right) \\
&=& \pi_0(ab|A) \left( \mathcal{R}_A^{ab} + \gamma \mathcal{P}_{AB}^{ab} V_0^{\pi_0}(B) \right) \\
&=& -4
$$

$$
V_1^{\pi_0}(B) 
&=& \sum_{a \in \mathcal{A}} \pi_0(a|B) \left( \mathcal{R}_B^a + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{Bs'}^a V_0^{\pi_0}(s') \right) \\
&=& \pi_0(ba|B) \left( \mathcal{R}_B^{ba} + \gamma \mathcal{P}_{BA}^{ba} V_0^{\pi_0}(A) \right)
+ \pi_0(bc|B) \left( \mathcal{R}_B^{bc} + \gamma \mathcal{P}_{BC}^{bc} V_0^{\pi_0}(C) \right) \\
&=& \frac{1}{2} \times (1 + 0) + \frac{1}{2} \times (2 + 0) \\
&=& 1.5
$$

$$
V_1^{\pi_0}(C) 
&=& \sum_{a \in \mathcal{A}} \pi_0(a|C) \left( \mathcal{R}_C^a + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{Cs'}^a V_0^{\pi_0}(s') \right) \\
&=& \pi_0(ca|C) \left( \mathcal{R}_C^{ca} + \gamma \mathcal{P}_{CA}^{ca} V_0^{\pi_0}(A) + \gamma \mathcal{P}_{CC}^{ca} V_0^{\pi_0}(C) \right) 
+ \pi_0(cb|C) \left( \mathcal{R}_C^{cb} + \gamma \mathcal{P}_{CB}^{cb} V_0^{\pi_0}(B) \right) \\
&=& \frac{1}{2} \times (8 + 0 + 0) + \frac{1}{2} \times (0 + 0) \\
&=& 4
$$

### 2.4

<img src="./pic/2_4.png" style="zoom:50%;" />

由贝尔曼公式
$$
Q^{\pi}(s, a) = \mathcal{R}_s^a + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a V^{\pi}(s)
$$

$$
Q^{\pi_1}(B, ba) 
= \mathcal{R}_B^{ba} + \gamma \mathcal{P}_{BA}^{ba} V_1^{\pi_0}(A)
= 1 + \frac{1}{2} \times (-4) = -1 \\
Q^{\pi_1}(B, bc) 
= \mathcal{R}_B^{bc} + \gamma \mathcal{P}_{BC}^{bc} V_1^{\pi_0}(C)
= 2 + \frac{1}{2} \times 4 = 4 \\
Q^{\pi_1}(C, ca) 
= \mathcal{R}_C^{ca} + \gamma \mathcal{P}_{CA}^{ca} V_1^{\pi_0}(A) + \gamma \mathcal{P}_{CC}^{ca} V_1^{\pi_0}(C)
= 8 + \frac{1}{2} \times \frac{3}{4} \times (-4) + \frac{1}{2} \times \frac{1}{4} \times (4)
= 7 \\
Q^{\pi_1}(C, cb) 
= \mathcal{R}_C^{cb} + \gamma \mathcal{P}_{CB}^{cb} V_1^{\pi_0}(B) 
= 0 + \frac{1}{2} \times 1.5 = 0.75
$$

得
$$
\pi_1(A) = ab \\
\pi_1(B) = bc \\
\pi_1(C) = ca
$$

## 3 Model-Free Prediction

<img src="./pic/3_0.png" style="zoom:50%;" />

### 3.1

<img src="./pic/3_1.png" style="zoom:50%;" />

首次访问的蒙特卡洛方法的更新公式如下

* 在每条轨迹中第一次遇到状态 $s$ 时

$$
N(s) \leftarrow N(s) + 1 \\
G(s) \leftarrow G(s) + G_t \\
$$

* 最终有 $V(s) = \frac{G(s)}{N(s)}$

轨迹 1：路径 $B \xrightarrow{-2} A \xrightarrow{+3} B \xrightarrow{-3} \text{Terminate}$

* $t=0$ 时，状态 $B$ 第一次出现，有 $G_0 = -2 + 3 - 3 = -2$
* $t=1$ 时，状态 $A$ 第一次出现，有 $G_1 = 3 - 3 = 0$

轨迹 1：路径 $A \xrightarrow{+3} A \xrightarrow{+2} B \xrightarrow{-4} A \xrightarrow{+4} B \xrightarrow{-3} \text{Terminate}$

* $t=0$ 时，状态 $A$ 第一次出现，有 $G_0 = 3 + 2 - 4 + 4 - 3 = 2$
* $t=2$ 时，状态 $B$ 第一次出现，有 $G_2 = -4 + 4 - 3 = -3$

综上，得
$$
V(A) = \frac{0+2}{2} = 1 \\
V(B) = \frac{-2-3}{2} = -2.5 \\
$$

### 3.2

<img src="./pic/3_2.png" style="zoom:50%;" />

时间差分方法 TD(0) 更新公式
$$
V(S_t) \leftarrow V(S_t) + \alpha (R_{t+1} + \gamma V(S_{t+1}) - V(S_t))
$$
初始值 $V(A)=0, V(B)=0$

轨迹 1： $B \xrightarrow{-2} A \xrightarrow{+3} B \xrightarrow{-3} \text{Term}$

1. $B \to A$ ($R=-2$)
   * $\delta = -2 + \gamma V(A) - V(B) = -2 + 0 - 0 = -2$
   * $V(B) \leftarrow 0 + 0.1(-2) = -0.2$
2. $A \to B$ ($R=+3$)
   * $\delta = 3 + \gamma V(B) - V(A) = 3 + (-0.2) - 0 = 2.8$
   * $V(A) \leftarrow 0 + 0.1(2.8) = 0.28$
3. $B \to \text{Term}$ ($R=-3$)
   * $\delta = -3 + 0 - V(B) = -3 - (-0.2) = -2.8$
   * $V(B) \leftarrow -0.2 + 0.1(-2.8) = -0.48$

轨迹 2： $A \xrightarrow{+3} A \xrightarrow{+2} B \xrightarrow{-4} A \xrightarrow{+4} B \xrightarrow{-3} \text{Term}$

1. **$A \to A$ ($R=+3$)**:
   - $\delta = 3 + V(A) - V(A) = 3$
   - $V(A) \leftarrow 0.28 + 0.1(3) = 0.58$
2. **$A \to B$ ($R=+2$)**:
   - $\delta = 2 + V(B) - V(A) = 2 + (-0.48) - 0.58 = 0.94$
   - $V(A) \leftarrow 0.58 + 0.1(0.94) = 0.674$
3. **$B \to A$ ($R=-4$)**:
   - $\delta = -4 + V(A) - V(B) = -4 + 0.674 - (-0.48) = -2.846$
   - $V(B) \leftarrow -0.48 + 0.1(-2.846) = -0.7646$
4. **$A \to B$ ($R=+4$)**:
   - $\delta = 4 + V(B) - V(A) = 4 + (-0.7646) - 0.674 = 2.5614$
   - $V(A) \leftarrow 0.674 + 0.1(2.5614) = 0.93014$
5. **$B \to \text{Term}$ ($R=-3$)**:
   - $\delta = -3 + 0 - V(B) = -3 - (-0.7646) = -2.2354$
   - $V(B) \leftarrow -0.7646 + 0.1(-2.2354) = -0.98814$

得到最终结果
$$
V(A) \approx 0.9301 \\
V(B) \approx -0.9881
$$

### 3.3

<img src="./pic/3_3.png" style="zoom:50%;" />

资格迹更新公式
$$
E_t(s) = \gamma \lambda E_{t-1}(s) + \mathbb{I}(S_t=s)
$$
$\gamma = 1$ 时，简化为 $E_t(s) = \lambda E_{t-1}(s) + \mathbb{I}(S_t=s)$

轨迹 1： $B \xrightarrow{} A \xrightarrow{} B \xrightarrow{} \text{Term}$

| t    | 状态 St | Et(A)                       | Et(B)                                       |
| ---- | ------- | --------------------------- | ------------------------------------------- |
| 0    | B       | $0$                         | $0 + 1 = 1$                                 |
| 1    | A       | $\lambda \cdot 0 + 1 = 1$   | $\lambda \cdot 1 = \lambda$                 |
| 2    | B       | $\lambda \cdot 1 = \lambda$ | $\lambda \cdot \lambda + 1 = \lambda^2 + 1$ |

轨迹 2： $A \xrightarrow{} A \xrightarrow{} B \xrightarrow{} A \xrightarrow{} B \xrightarrow{} \text{Term}$

| t    | 状态 St | Et(A)                                                        | Et(B)                                       |
| ---- | ------- | ------------------------------------------------------------ | ------------------------------------------- |
| 0    | A       | $0 + 1 = 1$                                                  | $0$                                         |
| 1    | A       | $\lambda \cdot 1 + 1 = \lambda + 1$                          | $\lambda \cdot 0 = 0$                       |
| 2    | B       | $\lambda (\lambda + 1) = \lambda^2 + \lambda$                | $\lambda \cdot 0 + 1 = 1$                   |
| 3    | A       | $\lambda (\lambda^2 + \lambda) + 1 = \lambda^3 + \lambda^2 + 1$ | $\lambda \cdot 1 = \lambda$                 |
| 4    | B       | $\lambda (\lambda^3 + \lambda^2 + 1)$                        | $\lambda \cdot \lambda + 1 = \lambda^2 + 1$ |

## 4 Q-Learning & Sarsa

<img src="./pic/4_0.png" style="zoom:50%;" />

### 4.1

<img src="./pic/4_1.png" style="zoom:50%;" />

```python
Q[s][a] += lr * (reward + (0.0 if done else gamma * np.max(Q[nexts])) - Q[s][a])
```

### 4.2

<img src="./pic/4_2.png" style="zoom:50%;" />

```python
Q = np.zeros((env.observation_space.n, env.action_space.n))
episode_reward = np.zeros((num_episodes,))

for i in range(num_episodes):
    tmp_episode_reward = 0
    s, info = env.reset()

    if np.random.rand() > e:
        a = int(np.argmax(Q[s]))
    else:
        a = int(np.random.randint(env.action_space.n))

    while True:
        nexts, reward, terminated, turcated, info = env.step(a)
        done = terminated or turcated

        if done:
            Q[s][a] += lr * (reward - Q[s][a])
            tmp_episode_reward += reward
            break

        if np.random.rand() > e:
            nexta = int(np.argmax(Q[nexts]))
        else:
            nexta = int(np.random.randint(env.action_space.n))

        Q[s][a] += lr * (reward + gamma * Q[nexts][nexta] - Q[s][a])

        tmp_episode_reward += reward
        s, a = nexts, nexta

    episode_reward[i] = tmp_episode_reward
    print("Total reward until episode", i + 1, ":", tmp_episode_reward)
    sys.stdout.flush()
    if i % 10 == 0:
        e = e * decay_rate

return Q, episode_reward
```

### 4.3

<img src="./pic/4_3.png" style="zoom:50%;" />

选取不同范围的lr，结果如下

![](pic/4_3_result_1.png)

![](pic/4_3_result_2.png)

可以看出

* 在学习率过小时 ($lr = 0.003, 0.01$)，学习较为缓慢，最终奖励在 -0.2 左右
* 学习率适中时 ($lr = 0.03, 0.05, 0.1$)，曲线先在前期上升，后在较高奖励区间震荡
* 而学习率过大时 ($lr = 0.3, 1.0$)，曲线震荡较快，且出现发散
  * 当 $lr=1.0$ 时，公式变为 $Q(s,a) \leftarrow R + \gamma \max Q(s',a')$，意味着算法完全抛弃了历史经验，只相信当前的单次观测

* Q-Learning 与 SARSA 在正常学习率时，表现很接近；而在 $lr=1.0$ 时，Q-Learning 表现更差

### 4.4

<img src="./pic/4_4.png" style="zoom:50%;" />

将每步的惩罚值增大到 -0.3，学习率固定为 0.1，进行多次测试，有

![](pic/4_4_result_1.png)

可以看出，最终学到的奖励都为负数

观察小人的行为，发现小人都选择掉进了离他最近的冰窟窿。推测原因可能为，修改每一步的惩罚为 -0.3 这一设置较不合理，探索大于三步时，获得的惩罚就会比直接掉进冰窟窿的惩罚大了。在这种情况下，算法会倾向于更快结束，而不是更多探索。

## 5 Policy Gradient

<img src="./pic/5_0.png" style="zoom:50%;" />

### 5.1

<img src="./pic/5_1.png" style="zoom:50%;" />

```python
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
```

### 5.2

<img src="./pic/5_2.png" style="zoom:50%;" />

```python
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
```

### 5.3

<img src="./pic/5_3.png" style="zoom:50%;" />

选取种子为0、21和42进行训练，得以下结果

REINFORCE 算法的训练损失曲线

![](pic/5_3_REINFORCE_loss_seeds.png)

REINFORCE 算法的测试平均总奖励曲线

![](pic/5_3_REINFORCE_reward_seeds.png)

TDActorCritic 算法的训练损失曲线

![](pic/5_3_TDActorCritic_loss_seeds.png)

TDActorCritic 算法的测试平均总奖励曲线

![](pic/5_3_TDActorCritic_reward_seeds.png)

从loss曲线图可以看出

* REINFORCE 算法的loss震荡剧烈，下降趋势不明显 
* TD Actor-critic 算法的loss能够迅速收敛至 0 附近，且震荡幅度较小
* 两者对比，蒙特卡洛方法方差较高，时序差分方法方差较低

从测试平均总奖励曲线可以看出

* 两种方法都可以达到最大奖励
* REINFORCE 的曲线容易出现大幅度的震荡，算法的稳定性略差
* TD Actor-critic 算法后期震荡幅度相对更小，且前期学习速度快，总体表现更好

## 6 声明

* 使用了 Gemini 与 Copilot 辅助理解相关概念

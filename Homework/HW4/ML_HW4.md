# 作业4: 强化学习

> 李天笑  软件33  2023012175  tx-li23@mails.tsinghua.edu.cn

## 2 Bellman Equation

<img src="./pic/2_0.png" style="zoom: 50%;" />

### 2.1

<img src="./pic/2_1.png" style="zoom:50%;" />

* 状态价值函数 $v_{\pi}(s)$ ：遵循策略 $\pi$，从状态 $s$ 开始所能获得的期望回报
  $$
  v_{\pi}(s) = \mathbb{E}_{\pi}[G_t | S_t=s]
  $$

* 其中回报函数 $G_t$ ：刻画 $t$ 时刻之后，未来所可能获得的奖励
  $$
  G_{t} = R_{t+1} + \gamma R_{t+2} + \dots = \sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1}
  $$

### 2.2

<img src="./pic/2_2.png" style="zoom:50%;" />
$$
v_{\pi}(s) = \mathbb{E}_{\pi}[R_{t+1} + \gamma v_{\pi}(S_{t+1}) | S_t = s]
$$

$$
v_{\pi}(s) = \sum_{a \in \mathcal{A}} \pi(a|s) \left( \mathcal{R}_s^a + \gamma \sum_{s' \in \mathcal{S}} \mathcal{P}_{ss'}^a v_{\pi}(s') \right)
$$

### 2.3

<img src="./pic/2_3.png" style="zoom:50%;" />



### 2.4

<img src="./pic/2_4.png" style="zoom:50%;" />



## 3 Model-Free Prediction

<img src="./pic/3_0.png" style="zoom:50%;" />

### 3.1

<img src="./pic/3_1.png" style="zoom:50%;" />



### 3.2

<img src="./pic/3_2.png" style="zoom:50%;" />



### 3.3

<img src="./pic/3_3.png" style="zoom:50%;" />



## 4 Q-Learning & Sarsa

<img src="./pic/4_0.png" style="zoom:50%;" />

### 4.1

<img src="./pic/4_1.png" style="zoom:50%;" />



### 4.2

<img src="./pic/4_2.png" style="zoom:50%;" />



### 4.3

<img src="./pic/4_3.png" style="zoom:50%;" />



### 4.4

<img src="./pic/4_4.png" style="zoom:50%;" />



## 5 Policy Gradient

<img src="./pic/5_0.png" style="zoom:50%;" />

### 5.1

<img src="./pic/5_1.png" style="zoom:50%;" />



### 5.2

<img src="./pic/5_2.png" style="zoom:50%;" />



### 5.3

<img src="./pic/5_3.png" style="zoom:50%;" />



## 6 声明

* 使用了 Gemini 辅助理解相关概念

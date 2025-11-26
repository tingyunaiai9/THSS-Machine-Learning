# 作业2: 学习理论

> 李天笑  软件33  2023012175  tx-li23@mails.tsinghua.edu.cn

## 2 概率近似正确 (Probably Approximately Correct)

<img src="./pic/2_0.png" style="zoom:50%;" />

### 2.1 PAC 可学习性与非零近似误差

<img src="./pic/2_1.png" style="zoom:50%;" />

> $d$ 维线性空间的 VC-维是 $d+1$
>
> PAC 学习定理：对于一个二分类问题（标签为 $\{-1, +1\}$），一个假设空间 $\mathcal{H}$ 是 PAC 可学习的，当且仅当其 VC-维 ($d$) 是有限的

构造如下例子
- 输入空间：$\mathcal{X} = \mathbb{R}^2$（二维平面）
- 真实分布 $D$：数据点服从 XOR（异或）分布
  - 即第一、三象限为正类（+1），第二、四象限为负类（-1）
- 假设空间 $\mathcal{H}$：所有的线性分类器
  - 属于无限假设空间

由于线性分类器的 VC 维为 $d+1=3$，是有限的，由 PAC 学习定理，可知该假设空间是 PAC 可学习的

但 XOR 问题本质上线性不可分，该假设空间中表现最好的线性模型 $h^*$ 也无法达到 0 误差，最优的错误率 $\mathcal{E}(h^*)$ 至少是 25%，即 $\mathcal{E}(h^*) > 0$

### 2.2 不可知与可实现 PAC 学习定义的对比

<img src="./pic/2_2_0.png" style="zoom:50%;" />

#### 2.2.1

<img src="./pic/2_2_1.png" style="zoom:50%;" />

> 期望误差 Expected Error $\mathcal{E}(h)$ 的定义为
> $$
> \mathcal{E}(h) = \mathbb{E}_{(x,y)\sim D(x,y)} [l(h(x), y)]
> $$

由于真值函数 $f \in \mathcal{H}, y = f(x)$ ，可以取 $h^* = f$ ，此时期望误差为
$$
\mathcal{E}(h^*) 
= \mathbb{E}_{(x,y)\sim D(x,y)} [l(h^*(x), y)]
= \mathbb{E}_{(x,y)\sim D(x,y)} [l(f(x), f(x))]
= 0
$$
而 $\min_{h \in H} \mathcal{E}(h)$ 满足
$$
0 \le \min_{h \in H} \mathcal{E}(h) \le \mathcal{E}(h^*) =0
$$
得
$$
\min_{h \in H} \mathcal{E}(h) = 0
$$

#### 2.2.2

<img src="./pic/2_2_2.png" style="zoom:50%;" />

当 $\mathcal{H}$ 满足定义 1 时，即存在学习算法 $\mathcal{A} : \mathcal{D}^n \to h_{\mathcal{D}_n}$ 以及某个多项式函数 $\text{poly}()$，使得对于任意的 $\varepsilon, \delta > 0$，对所有输入-输出域 $\mathcal{X} \times \mathcal{Y}$ 上的分布 $D$，当样本复杂度 $n \ge \text{poly}(\frac{1}{\epsilon}, \frac{1}{\delta})$ 时，总有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(h_{\mathcal{D}_n}) - \mathcal{E}(h^*) \ge \epsilon] \le \delta
$$
其中 $h^* = \arg \min_{h \in \mathcal{H}} \mathcal{E}(h)$

则，当未知真值函数 $f \in \mathcal{H}, y = f(x)$ 时，对于所有输入域 $\mathcal{X}$ 上的分布 $D_{\mathcal{X}}$，对于由 $D_{\mathcal{X}}$ 与 $f$ 组合得到的 $\mathcal{X} \times \mathcal{Y}$ 上分布 $D$，当样本复杂度 $n \ge \text{poly}(\frac{1}{\epsilon}, \frac{1}{\delta})$ 时

由 2.2.1 中证明，$\min_{h \in H} \mathcal{E}(h) = 0$ ，即 $\mathcal{E}(h^*) = 0$ ，带入定义1中的不等式，有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(h_{\mathcal{D}_n}) \ge \epsilon] \le \delta
$$
即 $\mathcal{H}$ 满足定义 2，得证

#### 2.2.3

<img src="./pic/2_2_3.png" style="zoom:50%;" />

* 定义 1 在实际的机器学习的场景中更加适用

* 因为在实际应用场景中，图像生成、文本预测等任务极其复杂，选择的假设空间 $\mathcal{H}$ 通常无法完美包含真实的映射函数 $f$ ，存在近似误差 Approxination Error，最优误差 $\mathcal{E}(h^*) > 0$

  <img src="./pic/2_2_3_error.png" style="zoom:33%;" />

* 定义 2 要求 $\mathcal{E}(h^*) = 0$过于理想化，而定义 1 允许最优误差大于 0，仅要求算法能收敛到假设空间内的最优解，更符合实际情况

### 2.3 基于 NFL 定理的最大假设空间不可学习性

<img src="./pic/2_3.png" style="zoom:50%;" />

当 $\mathcal{X}$ 为无限集时，对于最大的假设空间 $\mathcal{H} = \{0, 1\}^{\mathcal{X}}$ ，由 No-Free-Lunch 定理，有

* 对任意的 $n < |\mathcal{X}|/2$ 及任意的学习算法 $\mathcal{A}: \mathcal{D}_n \mapsto h_{\mathcal{D}_n}$，总存在一个 $\mathcal{X} \times \mathcal{Y}$ 上的分布 $D$，使得

  * 存在一个标签函数 $f: \mathcal{X} \to \{0, 1\}$，满足 $\mathcal{E}(f) = 0$
  * 对 $\mathcal{D}_n$ 的选择，有至少 $1/7$ 的概率, 使得 $\mathcal{E}(h_{\mathcal{D}_n}) \ge 1/8$

* 此时有 $\mathcal{E}(h^*) = 0$ ，且
  $$
  \text{Pr}[\mathcal{E}(h_{\mathcal{D}_n}) \ge 1/8] \ge 1/7
  $$

使用反证法，若假设空间 $\mathcal{H} = \{0, 1\}^{\mathcal{X}}$​ 是 PAC-可学习的，则该假设空间需满足定义 1，即存在学习算法 $\mathcal{A} : \mathcal{D}^n \to h_{\mathcal{D}_n}$ 以及某个多项式函数 $\text{poly}()$，使得对于任意的 $\varepsilon, \delta > 0$，对所有输入-输出域 $\mathcal{X} \times \mathcal{Y}$ 上的分布 $D$，当样本复杂度 $n \ge \text{poly}(\frac{1}{\epsilon}, \frac{1}{\delta})$ 时，总有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(h_{\mathcal{D}_n}) - \mathcal{E}(h^*) \ge \epsilon] \le \delta
$$
其中 $h^* = \arg \min_{h \in \mathcal{H}} \mathcal{E}(h)$

此时 $\mathcal{E}(h^*) = 0$ ，取 $\varepsilon = 0.1, \delta = 0.1$，当样本复杂度 $n \ge \text{poly}(\frac{1}{\epsilon}, \frac{1}{\delta})$ 时，有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(h_{\mathcal{D}_n}) \ge 0.1] \le 0.1
$$
由于 $\mathcal{X}$ 为无限集，则对任意的 $n < |\mathcal{X}|/2$ ，存在 $n$ 满足 $n \ge \text{poly}(\frac{1}{\epsilon}, \frac{1}{\delta})$ ，此时有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(h_{\mathcal{D}_n}) \ge 0.1] \ge \text{Pr}[\mathcal{E}(h_{\mathcal{D}_n}) \ge 1/8] \ge 1/7 > 0.1
$$
与假设矛盾，故 $\mathcal{H}=\{0,1\}^{\mathcal{X}}$ 不是 PAC-可学习的

## 3 轴对齐矩形的学习

<img src="./pic/3_0_1.png" style="zoom:50%;" />

<img src="./pic/3_0_2.png" style="zoom:50%;" />

### 3.1 误差与区域重叠的几何关系

<img src="./pic/3_1.png" style="zoom:50%;" />

使用反证法，假设误差 $\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon$ ，且 $R_{\mathcal{D}_n}$ 与所有四个条带 $r_1, r_2, r_3, r_4$ 都有重叠

由于 $R_{\mathcal{D}_n}$ 是轴对齐矩形，若它与 $R$ 四周各边的条带 $r_i$ 均相交，则其未覆盖的区域（误差区域）$R \setminus R_{\mathcal{D}_n}$ 将完全被包含在四个条带的并集 $\bigcup_{i=1}^4 r_i$ 之中

为了保证误差上界的紧致性，假设数据分布是连续的，因此可以取到恰好包含 $\epsilon/4$ 概率质量的条带。在这种假设下，可以直接取等号，即
$$
P(r_i) = \frac{\epsilon}{4}
$$
根据概率的可加性和单调性，有
$$
\mathcal{E}(R_{\mathcal{D}_n}) = P(R \setminus R_{\mathcal{D}_n}) \le P(\bigcup_{i=1}^4 r_i) \le \sum_{i=1}^4 P(r_i) = 4 \times \frac{\epsilon}{4} = \epsilon
$$
与 $\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon$ 矛盾，故假设不成立，则有：如果误差 $\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon$ ，那么 $R_{\mathcal{D}_n}$ 必然和某个 $r_i$ 不重叠，即
$$
\{ \mathcal{E}(R_{\mathcal{D}_n}) > \epsilon \} \subset \bigcup_{i=1}^4 \{ R_{\mathcal{D}_n} \cap r_i = \emptyset\}
$$

### 3.2 单条带不重叠概率

<img src="./pic/3_2.png" style="zoom:50%;" />

$R_{\mathcal{D}_n}$ 是包含所有训练集中正例的最小矩形，如果 $R_{\mathcal{D}_n}$ 与条带 $r_i$ 没有重叠，说明训练集中没有任何一个正例落在了条带 $r_i$ 里

其中，每个样本落入区域 $r_i$ 的概率是固定的$P(r_i) \ge \epsilon/4$ ，满足独立同分布

单个样本 $x$ 落入 $r_i$ 的概率是 $P(x \in r_i) \ge \epsilon/4$ ，单个样本不落入 $r_i$ 的概率是 $1 - P(x \in r_i) \le 1 - \epsilon/4$

由于 $n$ 条样本独立同分布，有 $n$ 条样本都不落入 $r_i$ 的概率为
$$
(1 - P(x \in r_i))^n \le (1 - \frac{\epsilon}{4})^n
$$
即
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\{R_{\mathcal{D}_n} \cap r_i = \emptyset\}] 
\le (1 - \frac{\epsilon}{4})^n
$$

### 3.3 任意条带不重叠概率 (联合界)

<img src="./pic/3_3.png" style="zoom:50%;" />

> Union Bound（联合界）
> $$
> P(A \cup B) \le P(A) + P(B) \\
> P(\cup A_i) \le \sum P(A_i)
> $$

使用 union bound 和 3.2 中结论，有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} \left[ \bigcup_{i=1}^{4} \{ R_{\mathcal{D}_n} \cap r_i = \emptyset \} \right]
\le \sum_{i=1}^4 \underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\{R_{\mathcal{D}_n} \cap r_i = \emptyset\}] 
\le 4 \times (1 - \frac{\epsilon}{4})^n
$$

### 3.4 泛化误差概率上界证明

<img src="./pic/3_4.png" style="zoom:50%;" />

由 3.1 中结论，如果误差 $\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon$ ，那么 $R_{\mathcal{D}_n}$ 必然和某个 $r_i$ 不重叠，即

$$
\{ \mathcal{E}(R_{\mathcal{D}_n}) > \epsilon \} \subset \bigcup_{i=1}^4 \{ R_{\mathcal{D}_n} \cap r_i = \emptyset\}
$$
则有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon] 
\le \underset{\mathcal{D}_n \sim D^n}{\text{Pr}} \left[ \bigcup_{i=1}^{4} \{ R_{\mathcal{D}_n} \cap r_i = \emptyset \} \right]
$$
又由 3.3 中结论，有 $\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} \left[ \bigcup_{i=1}^{4} \{ R_{\mathcal{D}_n} \cap r_i = \emptyset \} \right]
\le 4 \times (1 - \frac{\epsilon}{4})^n$ 

利用不等式 $\forall x \in \mathbb{R}, 1-x \le e^{-x}$ ，有 $1 - \frac{\epsilon}{4} \le e^{\frac{\epsilon}{4}}, (1 - \frac{\epsilon}{4})^n \le \exp (-n \epsilon / 4)$ ，则有
$$
\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon] 
\le 4 \exp (-n \epsilon / 4)
$$

### 3.5 样本复杂度分析

<img src="./pic/3_5.png" style="zoom:50%;" />

由 3.4 中结论，$\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon] \le 4 \exp (-n \epsilon / 4)$ ，取 $\delta \ge 4 \exp (-n \epsilon / 4)$ ，此时有 $\underset{\mathcal{D}_n \sim D^n}{\text{Pr}} [\mathcal{E}(R_{\mathcal{D}_n}) > \epsilon] \le \delta$

解不等式 $\delta \ge 4 \exp (-n \epsilon / 4)$ ，得到 $n$ 满足
$$
n \ge \frac{4}{\epsilon} \ln(\frac{4}{\delta})
$$
故可以取多项式函数为
$$
\text{poly}\left(\frac{1}{\epsilon}, \frac{1}{\delta} \right) = \frac{4}{\epsilon} \ln(\frac{4}{\delta})
$$
注：该式子并不是严格的代数多项式，但增长速度不超过多项式，满足 PAC 学习中对样本复杂度的要求

## 4 有限假设空间的泛化界

<img src="./pic/4.png" style="zoom:50%;" />

>Hoeffding 不等式：对于独立随机变量 $X_1, \dots, X_n$，若满足 $a_i \le X_i \le b_i$，则对于任意 $\epsilon > 0$
>
>$$
>P\left(\left|\sum_{i=1}^n (X_i - \mathbb{E}X_i)\right| \ge \epsilon\right) \le 2 \exp\left[-\frac{2\epsilon^2}{\sum_{i=1}^n (b_i - a_i)^2}\right]
>$$
>

设随机变量 $Z_i = \mathbb{I}[f(x_i) = +1]$，表示第 $i$ 个样本是否为正例， $Z_1, \dots, Z_n$ 为独立随机变量

则有 $Z_i \in \{0, 1\}, 0 \le Z_i \le 1$ ，可以取 $a_i = 0, b_i = 1$

且 $Z_i$ 的期望是 $\mathbb{E}[Z_i] = p_+$ ，$n$ 个样本的均值是 $\bar{Z} = \frac{1}{n}\sum_{i=1}^n Z_i = \hat{p}_+$

使用 Hoeffding 不等式，对于独立变量 $Z_i \in [a, b]$，有：
$$
P\left(\left|\frac{1}{n}\sum_{i=1}^n Z_i - \mathbb{E}[Z]\right| \ge \epsilon\right) \le 2 \exp\left(-\frac{2n\epsilon^2}{(b-a)^2}\right)
$$
带入，得到
$$
P(|\hat{p}_+ - p_+| \ge \epsilon) \le 2 \exp\left(-\frac{2n\epsilon^2}{(1-0)^2}\right) = 2 \exp(-2n\epsilon^2)
$$
取 $2 \exp(-2n\epsilon^2) = \delta$ ，解得 $\epsilon = \sqrt{\frac{\ln(2/\delta)}{2n}}$ ，即
$$
P(|\hat{p}_+ - p_+| \ge \sqrt{\frac{\ln(2/\delta)}{2n}}) \le \delta
$$
则有：$|\hat{p}_+ - p_+| \le \sqrt{\frac{\ln(2/\delta)}{2n}}$ 成立的概率至少为 $1-\delta$ ，得证

## 5 无限假设空间的泛化界

### 5.1 Rademacher 复杂度

> 给定一个包含 $n$ 个样本的数据集 $S = \{z_1, z_2, \dots, z_n\}$，$\sigma_i$ 为独立同分布的 Rademacher 随机变量，满足 $P(\sigma_i = 1) = P(\sigma_i = -1) = 1/2$ 
>
> 函数空间 $\mathcal{H}$ 在该样本集上的 **经验 Rademacher 复杂度**
> $$
> \hat{\mathcal{R}}_S(\mathcal{H}) = \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i h(z_i) \right]
> $$
> **期望 Rademacher 复杂度**
> $$
> \mathcal{R}_n(\mathcal{H}) 
> = \mathbb{E}_{S \sim D^n} \left[ \hat{\mathcal{R}}_{S_n}(\mathcal{H}) \right]
> = \mathbb{E}_{S_n \sim D^n} \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i h(z_i) \right]
> $$

<img src="./pic/5_1_0.png" style="zoom:50%;" />

#### 5.1.1 单调性

<img src="./pic/5_1_1.png" style="zoom:50%;" />

> 上确界 sup 的性质
>
> * 若 $A \subseteq B$，则 $\sup_{x \in A} f(x) \le \sup_{x \in B} f(x)$
> * $\sup_{x, y} (f(x) + g(y)) = \sup_x f(x) + \sup_y g(y)$ （当 $x$ 和 $y$ 相互独立选择时）
> * $\sup_x c \cdot f(x) = c \cdot \sup_x f(x)$ （若 $c > 0$）
>
> 期望 ($\mathbb{E}$) 的线性性质：$\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$

对于任意固定的样本 $S$ 和噪声 $\sigma$，由于 $\mathcal{H} \subseteq \mathcal{H}'$，根据上确界的定义，有
$$
\sup_{h \in \mathcal{H}} \sum_{i=1}^n \sigma_i h(x_i) \le \sup_{h \in \mathcal{H}'} \sum_{i=1}^n \sigma_i h(x_i)
$$
对两边同时取期望 $\mathbb{E}_\sigma$ 并除以 $n$，不等号保持不变，再对 $S$ 取期望 $\mathbb{E}_{S_n \sim D^n}$，得到 Rademacher 复杂度的单调性性质：若 $\mathcal{H} \subseteq \mathcal{H}'$，则 $\mathcal{R}_n(\mathcal{H}) \le \mathcal{R}_n(\mathcal{H}')$

#### 5.1.2 缩放

<img src="./pic/5_1_2.png" style="zoom:50%;" />

$$
\mathcal{R}_n(\mathcal{H}) 
= \mathbb{E}_{S \sim D^n} \left[ \hat{\mathcal{R}}_{S_n}(\mathcal{H}) \right]
= \mathbb{E}_{S_n \sim D^n} \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i h(z_i) \right] \\
\mathcal{R}_n(\alpha \mathcal{H}) 
= \mathbb{E}_{S \sim D^n} \left[ \hat{\mathcal{R}}_{S_n}(\alpha \mathcal{H}) \right]
= \mathbb{E}_{S_n \sim D^n} \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i (\alpha h(z_i)) \right]
$$
其中，对于 
$$
\mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i (\alpha h(z_i)) \right] = \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{\alpha}{n} \sum_{i=1}^n \sigma_i  h(z_i) \right]
$$

* 当 $\alpha \ge 0$ 时，$\sup (\alpha \cdot \text{Sum}) = \alpha \cdot \sup (\text{Sum})$ ，于是有 $\hat{\mathcal{R}}_S(\alpha \mathcal{H}) = \alpha \hat{\mathcal{R}}_S(\mathcal{H})$

* 当 $\alpha < 0$ 时，$\sup (\alpha \cdot \text{Sum}) = \alpha \cdot \inf (\text{Sum}) = -\alpha \cdot \sup (-\text{Sum})$ ，由于$\sigma$ 分布是对称的，有 $\mathbb{E}[\sup (-\text{Sum})] = \mathbb{E}[\sup (\text{Sum})]$ ，从而有 $\hat{\mathcal{R}}_S(\alpha \mathcal{H}) = -\alpha \hat{\mathcal{R}}_S(\mathcal{H})$

* 综上，再对 $S$ 取期望 $\mathbb{E}_{S_n \sim D^n}$，可以得到 Rademacher 复杂度的缩放性质
  $$
  \forall \alpha \in \mathbb{R}, \mathcal{R}_n(\alpha \mathcal{H}) = |\alpha| \mathcal{R}_n(\mathcal{H})
  $$

#### 5.1.3 线性组合

<img src="./pic/5_1_3.png" style="zoom:50%;" />

当变量独立选择时，有 $\sup(A+B) = \sup A + \sup B$

而此时，$h$ 和 $h'$ 是分别从两个独立的集合中选取的，可以分别选择最优的 $h$ 和最优的 $h'$ ，从而有
$$
\sup_{h \in \mathcal{H}, h' \in \mathcal{H}'} \sum_{i=1}^n \sigma_i (h(x_i) + h'(x_i)) \\
=  \sup_{h \in \mathcal{H}, h' \in \mathcal{H}'} \left( \sum_{i=1}^n \sigma_i h(x_i) + \sum_{i=1}^n \sigma_i h'(x_i) \right) \\
=  \sup_{h \in \mathcal{H}} \left( \sum_{i=1}^n \sigma_i h(x_i) \right) + \sup_{h' \in \mathcal{H}'} \left( \sum_{i=1}^n \sigma_i h'(x_i) \right) 
$$
两边同时取期望 $\mathbb{E}_\sigma$ 并除以 $n$，使用期望的线性性质，等号保持不变，得到
$$
\hat{\mathcal{R}}_S(\mathcal{H} + \mathcal{H}') = \hat{\mathcal{R}}_S(\mathcal{H}) + \hat{\mathcal{R}}_S(\mathcal{H}')
$$
再对 $S$ 取期望 $\mathbb{E}_{S_n \sim D^n}$，可以得到 Rademacher 复杂度的线性组合性质
$$
\mathcal{R}_n(\mathcal{H} + \mathcal{H}') = \mathcal{R}_n(\mathcal{H}) + \mathcal{R}_n(\mathcal{H}')
$$

#### 5.1.4 凸包

<img src="./pic/5_1_4.png" style="zoom:50%;" />

* 由 $\mathcal{H} \subseteq \text{convex-hull}(\mathcal{H})$，由 5.1.1 中证明的 Rademacher 复杂度的单调性性质，有
  $$
  \mathcal{R}_n(\mathcal{H}) \le \mathcal{R}_n(\text{convex-hull}(\mathcal{H}))
  $$

* 凸包中的任意函数 $f$ 可以写成基函数的线性组合：$f(x) = \sum_j \lambda_j h_j(x)$，其中 $\sum \lambda_j = 1, \lambda_j \ge 0$ ，则有
  $$
  \sup_{f \in \text{conv}(\mathcal{H})} \sum_{i=1}^n \sigma_i f(x_i) = \sup_{\lambda} \sum_j \lambda_j \left( \sum_{i=1}^n \sigma_i h_j(x_i) \right)
  $$
  由线性函数的最大值在顶点处取得，对于上述加权和有
  $$
  \sup_{\lambda} \sum_j \lambda_j \left( \sum_{i=1}^n \sigma_i h_j(x_i) \right) \le \max_j (\sum_i \sigma_i h_j(x_i)) = \sup_{h \in \mathcal{H}} \sum_i \sigma_i h(x_i)
  $$
  从而，两边同时取期望 $\mathbb{E}_\sigma$ 并除以 $n$，有 $\hat{\mathcal{R}}_S(\text{convex-hull}(\mathcal{H})) \le \hat{\mathcal{R}}_S(\mathcal{H})$

  再对 $S$ 取期望 $\mathbb{E}_{S_n \sim D^n}$，有
  $$
  \mathcal{R}_n(\text{convex-hull}(\mathcal{H})) \le \mathcal{R}_n(\mathcal{H})
  $$

* 综上，可以得到 Rademacher 复杂度的凸包性质
  $$
  \mathcal{R}_n(\text{convex-hull}(\mathcal{H})) = \mathcal{R}_n(\mathcal{H})
  $$

### 5.2 增长函数

<img src="./pic/5_2.png" style="zoom:50%;" />

> 增长函数 (Growth Function)： $\Pi_{\mathcal{H}}(n)$ 为假设空间 $\mathcal{H}$ 在任意 $n$ 个样本点上能产生的最大不同二分类结果（Dichotomies）的数量
> $$
> \Pi_{\mathcal{H}}(n) = \max_{\{x_1, ..., x_n\} \subseteq \mathcal{X}} |\{ (h(x_1), ..., h(x_n)) : h \in \mathcal{H} \}|
> $$
> Massart's Lemma 推论：Rademacher 复杂度与增长函数的关系
> $$
> \mathcal{R}_n(\mathcal{H}) \le \sqrt{\frac{2 \ln \Pi_{\mathcal{H}}(n)}{n}}
> $$

对于函数族 $\mathcal{H} = \{h_{[a,b]} | a, b \in \mathbb{R}, a \le b\}$，它将实轴上的样本点分为两类：落在区间 $[a, b]$ 内的为 $+1$，落在区间外的为 $-1$ 

于是得到对样本的要求：对于排好序的样本点，所有正例 $+1$ 必须是连续相邻的

从而可得：对于一维实数轴上的 $n$ 个点，假设空间 $\mathcal{H}$ 产生的二分对应于样本序列中连续的 $+1$ 片段，有以下两种情况

1. 在 $n+1$ 个可能的切分点（样本间隙及两端）中选择 2 个作为区间的起点和终点，即 $\binom{n+1}{2}$ 种非空情况
2. 全为 $-1$ 的空集情况

可得增长函数为
$$
\Pi_{\mathcal{H}}(n) = \binom{n+1}{2} + 1 = \frac{n(n+1)}{2} + 1
$$
根据Massart's Lemma 推论，ademacher 复杂度满足 $\mathcal{R}_n(\mathcal{H}) \le \sqrt{\frac{2 \ln \Pi_{\mathcal{H}}(n)}{n}}$ ，代入可得
$$
\mathcal{R}_n(\mathcal{H}) \le \sqrt{\frac{2 \ln (\frac{n^2+n}{2} + 1)}{n}}
$$

### 5.3 VC 维

#### 5.3.1

<img src="./pic/5_3_1.png" style="zoom:50%;" />

> VC 维：$VCdim(\mathcal{H}) = \max \{ n : \Pi_{\mathcal{H}}(n) = 2^n \}$
>
> 打散 (Shattering)：能够对 $n$ 个点实现所有 $2^n$ 种标签组合

设假设空间 $\mathcal{H}$ 为平面上所有轴对齐矩形构成的假设空间

以下通过举例的方式，给出 $VCdim(\mathcal{H})$ 的下界，有 $VCdim(\mathcal{H}) \ge 4$

* 构造4个点，呈菱形排列，下图展示：对于这 4 个点的任意标签组合（其中旋转后相同的情况，只画了一个代表），总能画出一个轴对齐矩形，只包含正例点而不包含负例点

  <img src="pic/5_3_1_answer.png" style="zoom: 33%;" />

* 即，$\mathcal{H}$ 可以打散 4 个数据点的 $2^4$ 种可能，$VCdim(\mathcal{H}) \ge 4$

下证 $VCdim(\mathcal{H}) < 5$

* 考虑平面上任意 5 个点，找出其 $x, y$ 坐标的极值点（最左、最右、最上、最下），这些点（最多 4 个）构成了数据的边界，而剩下的点一定位于这些极值点围成的边界框内
* 若将这些边界点标记为正例，则根据矩形的凸性，位于边界内部的第 5 个点也必然被划分为正例，无法被标记为负例
* 因此假设空间 $\mathcal{H}$ 无法打散 5 个点，即 $VCdim(\mathcal{H}) < 5$

综上，$VCdim(\mathcal{H}) = 4$ ，即平面上所有轴对齐矩形构成的假设空间的 VC 维是4

#### 5.3.2

<img src="./pic/5_3_2.png" style="zoom:50%;" />

$f(x) = \sin(x+a)$ 是一个周期为 $2\pi$ 的函数

$\mathbb{I}[\sin(x+a)>0]$ 意味着当 $x+a \in (2k\pi, (2k+1)\pi)$ 时为正例，即，在圆周（模 $2\pi$）上的一个半圆区间分类器

以下通过举例的方式，说明 $VCdim(\mathcal{H}) \ge 2$

* 取 $x_1 = 0, x_2 = \pi/2$
* 通过调整 $a$ ，即平移正弦波，可以轻松实现 $(+1, +1), (+1, -1), (-1, +1), (-1, -1)$ 四种组合

下证 $VCdim(\mathcal{H}) < 3$

* 考虑任意 3 个点 $x_1, x_2, x_3$
* 若这 3 个点模 $2\pi$ 的意义下，距离不超过 $\pi$ ，则取中间的一个点为负类，取两边的两个点为正类，则无法通过一个半圆的区间来划分正类
* 若这 3 个点模 $2\pi$ 的意义下，距离超过了 $\pi$ ，则取这三个点都为正类，也无法通过一个半圆的区间来划分正类
* 综上，对于任意 3 个点 $x_1, x_2, x_3$，$\mathcal{H}$ 都无法将其打散，即 $VCdim(\mathcal{H}) < 3$

综上， $VCdim(\mathcal{H}) = 2$

#### 5.3.3

<img src="./pic/5_3_3.png" style="zoom:50%;" />

要证 $VCdim(\mathcal{H})$ 是 $+ \infin$ ，即证 $\forall m \in \mathbb{N}$ ，存在 $m$ 个点 $x_1, \dots, x_m$ 可以被 $\sin(ax)$ 打散

选择 $m$ 个具有指数衰减规律的点
$$
x_i = \frac{1}{2^{i-1}}, \quad i = 1, 2, \dots, m
$$
即样本点为 $\{1, 0.5, 0.25, \dots, 2^{-(m-1)}\}$

假设给定任意一种标签组合 $\boldsymbol{y} = (y_1, y_2, \dots, y_m)$，其中 $y_i \in \{-1, +1\}$ ，定义辅助变量 $b_i \in \{0, 1\}$

* 如果 $y_i = +1$（正例），令 $b_i = 0$
* 如果 $y_i = -1$（负例），令 $b_i = 1$

构造参数 $a$ 如下
$$
a = \pi \left( 1 + \sum_{k=1}^{m} b_k 2^{k-1} \right)
$$

* 这个 $a$ 本质上是一个二进制数，它的第 $k$ 位存储了第 $k$ 个样本的标签信息

对于 $\mathbb{I}[\sin(ax)>0]$ ，计算 $a \cdot x_i$
$$
a \cdot x_i = \pi \left( 1 + \sum_{k=1}^{m} b_k 2^{k-1} \right) \cdot 2^{-(i-1)} \\
= \pi 2^{-(i-1)} + \pi \sum_{k=1}^{m} b_k 2^{k-i}
$$
对于其中的求和项 $\sum_{k=1}^{m} b_k 2^{k-i}$ ，可以分成三部分

1. 高位 ($k > i$)：当 $k \ge i+1$ 时，$2^{k-i}$ 是偶数（$\ge 2$） $\implies \pi \cdot b_k 2^{k-i} = 2\pi \cdot (\text{整数})$，在 $\sin$ 函数中，这些项都是 $2\pi$ 的倍数，直接抵消为 0
2. 当前位 ($k = i$)：当 $k=i$ 时，$2^{k-i} = 2^0 = 1$ $\implies$ 这一项为 $\pi \cdot b_i$
3. 低位 ($k < i$) 与常数项：剩余部分包括 $\pi 2^{-(i-1)}$ 和 $k<i$ 的项，令残余项 $R_i = 2^{-(i-1)} + \sum_{k=1}^{i-1} b_k 2^{k-i}$， 因为这是一个公比为 $0.5$ 的等比数列求和，有 $0 < R_i < 1$

综上，有
$$
a x_i \equiv \pi b_i + \pi R_i \pmod{2\pi}, \quad \text{其中 } 0 < R_i < 1
$$

* 当正例情况，$y_i=+1$ 时，此时 $b_i=0$ ， $a x_i \equiv 0 + \pi R_i \in (0, \pi)$ ， $\sin(a x_i) > 0$，分类结果为 $+1$，与 $y_i$ 一致
* 当正负例情况，$y_i=-1$ 时，此时 $b_i=1$ ， $a x_i \equiv \pi + \pi R_i \in (\pi, 2\pi)$ ， $\sin(a x_i) < 0$，分类结果为 $-1$，与 $y_i$ 一致

即，对于任意 $m$ 和任意标签组合，都能构造出一个 $a$ 使得模型能正确分类

因此 VC 维为 $+\infty$

## 6 记忆器问题

<img src="./pic/6_0.png" style="zoom:50%;" />

### 6.1 假设空间的嵌套性与表达能力

<img src="./pic/6_1.png" style="zoom:50%;" />

$\forall k \ge 1$ ，对于 k-记忆器假设空间 $\mathcal{H}_k$ ，$\mathcal{H}_k$ 中的任意函数 $h$ 由 $k$ 个参数 $\{x_1, x_2, \dots, x_k\}$ 决定，它预测这些点为 $+1$，其余为 $-1$

$\forall h_{x_1, x_2, \cdots, x_k} \in \mathcal{H_k}$ ，可以在 (k+1)-记忆器假设空间 $\mathcal{H}_{k+1}$ 中构造一个构造一个函数 $h'_{x_1, x_2, \dots, x_k, x_k}$（将第 $k$ 个参数重复一次）

由于集合元素的唯一性，记忆集不变，故 $h \equiv h'$

从而有，$\mathcal{H}_k \subset \mathcal{H}_{k+1}$

**$\mathcal{H}_1$ 在 $\{x_1, x_2, x_3, x_4\}$ 上的输出**

* $\mathcal{H}_1$ 可以记忆一个点，该样本点可能在 $\{x_1, x_2, x_3, x_4\}$ 中，也可能是学习过程中没出现过的样本点
* 故 $\mathcal{H}_1$ 在该样本集上可能的输出有5种
  * $(+1, -1, -1, -1)$
  * $(-1, +1, -1, -1)$
  * $(-1, -1, +1, -1)$
  * $(-1, -1, -1, +1)$
  * $(-1, -1, -1, -1)$

**$\mathcal{H}_2$ 在 $\{x_1, x_2, x_3, x_4\}$ 上的输出**

* $\mathcal{H}_2$ 可以记忆 2 个点，这些点可能在 $\{x_1, x_2, x_3, x_4\}$ 中，也可能是学习过程中没出现过的样本点，且可能是相同的样本点
* 故 $\mathcal{H}_2$ 在 $\{x_1, x_2, x_3, x_4\}$ 中，可以记忆 2 个不同的点、1 个点、0个点
* $\mathcal{H}_2$ 在该样本集上可能的输出有 $\binom{4}{2} + 4 + 1 = 11$ 种
  * $(+1, +1, -1, -1)$
  * $(+1, -1, +1, -1)$
  * $(+1, -1, -1, +1)$
  * $(-1, +1, +1, -1)$
  * $(-1, +1, -1, +1)$
  * $(-1, -1, +1, +1)$
  * $(+1, -1, -1, -1)$
  * $(-1, +1, -1, -1)$
  * $(-1, -1, +1, -1)$
  * $(-1, -1, -1, +1)$
  * $(-1, -1, -1, -1)$

### 6.2 经验 Rademacher 复杂度的上界推导

<img src="./pic/6_2.png" style="zoom:50%;" />

>经验 Rademacher 复杂度：$\hat{\mathcal{R}}_S(\mathcal{H}) = \mathbb{E}_{\sigma} [\sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i h(x_i)]$

设 $h$ 将集合 $I$ 中的样本预测为 $+1$（$|I| \le k$），其余预测为 $-1$，则有
$$
\sum_{i=1}^n \sigma_i h(x_i) = \sum_{i \in I} \sigma_i (+1) + \sum_{i \notin I} \sigma_i (-1)
$$
由 $\sum_{i \notin I} \sigma_i (-1) = \sum_{i=1}^n (-\sigma_i) - \sum_{i \in I} (-\sigma_i) = -\sum_{i=1}^n \sigma_i + \sum_{i \in I} \sigma_i$ ，代入有
$$
\sum_{i=1}^n \sigma_i h(x_i) = \sum_{i \in I} \sigma_i + \left( -\sum_{j=1}^n \sigma_j + \sum_{i \in I} \sigma_i \right) = 2\sum_{i \in I} \sigma_i - \sum_{j=1}^n \sigma_j
$$
代入经验 Rademacher 复杂度，有
$$
\hat{\mathcal{R}}_S = \frac{1}{n} \mathbb{E}_{\sigma} \left[ \sup_{|I|\le k} \left( 2\sum_{i \in I} \sigma_i - \sum_{j=1}^n \sigma_j \right) \right] \\
= \frac{2}{n} \mathbb{E}_{\sigma} \left[ \sup_{|I|\le k} \sum_{i \in I} \sigma_i \right] - \frac{1}{n} \mathbb{E}_{\sigma} \left[ \sum_{j=1}^n \sigma_j \right] \\
= \frac{2}{n} \mathbb{E}_{\sigma} \left[ \sup_{|I|\le k} \sum_{i \in I} \sigma_i \right]
$$
对于 $\sup_{|I|\le k} \sum_{i \in I} \sigma_i$ ，要最大化 $\sum_{i \in I} \sigma_i$ ，可以只挑选那些 $\sigma_i = +1$ 的项

由于 $|I| \le k$ ，有 $\sum_{i \in I} \sigma_i \le k$ ，$\sup_{|I|\le k} \sum_{i \in I} \sigma_i \le k$ ，于是有
$$
\hat{\mathcal{R}}_S 
= \frac{2}{n} \mathbb{E}_{\sigma} \left[ \sup_{|I|\le k} \sum_{i \in I} \sigma_i \right] 
\le \frac{2}{n} \cdot k = \frac{2k}{n}
$$

### 6.3 泛化误差界与 PAC 可学习性证明

<img src="./pic/6_3.png" style="zoom:50%;" />

使用基于经验 Rademacher 复杂度的泛化界公式
$$
\mathcal{E}(h) \le \hat{\mathcal{E}}(h) + 2 \hat{\mathcal{R}}_S(\mathcal{H}_k) + 3\sqrt{\frac{\ln(2/\delta)}{2n}}
$$
将 6.2 的结论 $\hat{\mathcal{R}}_S(\mathcal{H}_k) \le \frac{2k}{n}$ 代入，有
$$
\mathcal{E}(h) \le \hat{\mathcal{E}}(h) + \frac{4k}{n} + 3\sqrt{\frac{\ln(2/\delta)}{2n}}
$$
以下证明 $\mathcal{H}_k$ 是 PAC 可学习的

对于固定的 $k$，当样本量 $n \to \infty$ 时，有

* $\frac{4k}{n} \to 0$
* $\sqrt{\frac{\ln(2/\delta)}{2n}} \to 0$
* 这意味着对于任意精度 $\epsilon$，存在多项式级别的样本复杂度 $n$ 使得泛化误差有界，因此 $\mathcal{H}_k$ 是 PAC 可学习的

### 6.4 无穷并集假设空间的 VC 维

<img src="./pic/6_4.png" style="zoom:50%;" />

$\mathcal{H}$ 的 VC 维是 $+ \infin$

$\mathcal{H}$ 包含了所有的 $k$-记忆器，即它可以记忆任意数量的样本

对于任意大小为 $m$ 的样本集，其中的任意一种标签组合（假设有 $j$ 个正例），都可以被 $\mathcal{H}_j \subset \mathcal{H}$ 中的某个假设完美拟合

即，$\mathcal{H}$ 能打散任意大小的样本集，其 VC 维为无穷大

## 7 声明

* 使用了 Gemini 辅助理解相关概念

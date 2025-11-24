# 作业2: 学习理论

> 李天笑  软件33  2023012175  tx-li23@mails.tsinghua.edu.cn

## 2 概率近似正确 (Probably Approximately Correct)

<img src="./pic/2_0.png" style="zoom:50%;" />

### 2.1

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

### 2.2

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



#### 2.2.3

<img src="./pic/2_2_3.png" style="zoom:50%;" />



### 2.3

<img src="./pic/2_3.png" style="zoom:50%;" />



## 3 轴对齐矩形的学习

<img src="./pic/3_0_1.png" style="zoom:50%;" />

<img src="./pic/3_0_2.png" style="zoom:50%;" />

### 3.1

<img src="./pic/3_1.png" style="zoom:50%;" />



### 3.2

<img src="./pic/3_2.png" style="zoom:50%;" />



### 3.3

<img src="./pic/3_3.png" style="zoom:50%;" />



### 3.4

<img src="./pic/3_4.png" style="zoom:50%;" />



### 3.5

<img src="./pic/3_5.png" style="zoom:50%;" />



## 4 有限假设空间的泛化界

<img src="./pic/4.png" style="zoom:50%;" />



## 5 无限假设空间的泛化界

### 5.1 Rademacher 复杂度

<img src="./pic/5_1_0.png" style="zoom:50%;" />

#### 5.1.1

<img src="./pic/5_1_1.png" style="zoom:50%;" />



#### 5.1.2

<img src="./pic/5_1_2.png" style="zoom:50%;" />



#### 5.1.3

<img src="./pic/5_1_3.png" style="zoom:50%;" />



#### 5.1.4

<img src="./pic/5_1_4.png" style="zoom:50%;" />



### 5.2 增长函数

<img src="./pic/5_2.png" style="zoom:50%;" />



### 5.3 VC 维

#### 5.3.1

<img src="./pic/5_3_1.png" style="zoom:50%;" />



#### 5.3.2

<img src="./pic/5_3_2.png" style="zoom:50%;" />



#### 5.3.3

<img src="./pic/5_3_3.png" style="zoom:50%;" />



## 6 记忆器问题

<img src="./pic/6_0.png" style="zoom:50%;" />

### 6.1

<img src="./pic/6_1.png" style="zoom:50%;" />



### 6.2

<img src="./pic/6_2.png" style="zoom:50%;" />



### 6.3

<img src="./pic/6_3.png" style="zoom:50%;" />



### 6.4

<img src="./pic/6_4.png" style="zoom:50%;" />

# Machine Learning

> 李天笑  软件33  litianxiao05@163.com

## 1 Introduction

### 1.1 Machine Learning

* 机器学习程序：一组程序，驱动计算机从数据中进行学习
* 基础：计算科学、统计学
* 深度学习：将非结构化数据（图像、视频、词），变成向量；也叫表征学习
  * 深度学习与统计学习的区别

#### 1.1.1 ==The Framework==

**An Example: Spam Filtering**

* 特称抽取：手工
* 特称学习：机器学习

**Components of Learning**

<img src="pic/image-20250915155328970.png" alt="image-20250915155328970" style="zoom: 67%;" />

* 收集 $n$ 条数据
* 假设函数形式：假设空间 hypothesis space $\mathcal{H}$
  * 假设空间一定是假的，与目标函数 $f$ 的距离？靠理解决定
* 学习算法 learning algorithm $\mathcal{A}$ ：找到最好的假设 $h$ ，逼近 $f$ ，与目标函数尽量一致

<img src="pic/image-20250915160545308.png" alt="image-20250915160545308" style="zoom:67%;" />

**Hypothesis Space**

* 假设空间，候选函数族
* 参数化：$h_{\theta}(x)$ ，$x$ 为输入，$\theta$ 为参数；带有参数的模型统称为参数化模型

**Loss Function**

* 损失函数，衡量 $h(x)$ 和 $y$ 之间的误差
* 统计学习：如何定义更好的损失函数？
* 深度学习：解决假设空间的问题，逐层累加，对不同的函数进行累加，深度神经网络能表达复合的、非线性的复杂函数

**Machine Learning Paradigms**

* 机器学习的三大范式：监督学习、无监督学习、强化学习

<img src="pic/image-20250915161247948.png" alt="image-20250915161247948" style="zoom:67%;" />

* 监督学习：样本的 $y$ 知道
  * 分类：监督+离散
  * 回归：监督+连续
* 无监督学习：样本的 $y$ 不知道，不标数据
  * 聚类：无监督+离散
  * 嵌入：无监督+连续
* 半监督学习：一部分样本的 $y$ 知道
* 自监督学习：介于监督学习和无监督学习中间
  * 监督学习代价太大
  * 无监督学习学不到什么东西

**Reinforcement Learning**

<img src="pic/image-20250915162704961.png" alt="image-20250915162704961" style="zoom:67%;" />

* 强化学习，不能告诉正确的 $y$ ，但能给出奖励信号 reward

#### 1.1.2 No Free Lunch Theorem（不要求）

* 建模尽量优雅、简单
* 如非必要，勿增实体

<img src="pic/image-20250915164002276.png" alt="image-20250915164002276" style="zoom:67%;" />

* 原来的问题是有真解的
* 学习器学习到的东西，有超过 $\frac{1}{7}$ 的概率，学到的误差 $\geq \frac{1}{8}$
  * 学习有一定的概率学不到
* 学不好：数据少/函数设计不好……

#### 1.1.3 ==Model Selection==

* 模型选择，优中选优
* 超参数
  * 无处不在：线性空间的维度
  * 超参数是学习模型自己不能学会的，需要人手工去调的；参数是模型可学习的

**Components of Learning**

<img src="pic/image-20250915164820263.png" alt="image-20250915164820263" style="zoom:67%;" />

* 将红色框中的部分，重复多次，得到多个模型的实例

**Training and Test Data**

* 数据：训练集 + 验证集 + 测试集
  * 避免测试集调参！
  * 离线数据：训练数据 + 验证数据
  * 在线数据：测试数据，在模型真正部署之后，会遇到的

**Cross Validation**

* 交叉验证，k折交叉验证，结果取平均，结果方差更小
  * 留一交叉验证，$N$ 条数据，$N-1$ 用于训练，1 用于验证，使用于数据量很小的时候
* 前面的方法可能会造成数据的浪费，有的数据没有被用于训练

### 1.2 K-Nearest Neighbors (KNN)

K-近邻

**Nearest-Neighbor（1NN）**

* 基础：距离函数的定义

**K-Nearest Neighbors (KNN)**

* 找到 $x$ 的 $k$ 个邻居，做最大投票，得到 $x$ 的类
  * $O(nd)$
  * $n >> 2^d$ 时，使用 KD 树，$O(2^d \log n)$
* 度量标准：什么是相似、相关？涉及到大量的度量函数，综合考虑
* 优势：样本越多 $n$ 越大，模型能力越强
* 超参数：$k$
* 决策面不一定连续

**The Effect of K**

* $k$ 过小，过拟合
* $k$ 过大，会学到一个过于光滑的决策面，欠拟合

<img src="pic/image-20250922153805866.png" alt="image-20250922153805866" style="zoom:67%;" />

* $k$ 越小，训练误差越小；测试误差为U型曲线
* 注意不要在测试集上调参！调参时使用验证误差，在验证集上调参
* 实际使用中，$k$ 一般取7，9，10，11左右

**KNN: Inductive Bias**

* 归纳偏好1：在空间中相近的数据点，有相似的标签
  * 该假设不一定都成立
* 归纳偏好2：认为所有维度是平等的
  * 算欧氏距离时，每一个维度上没有加权
* 归纳偏好：背后最本质的假设，先验知识

**Feature Normalization**

* 标准化：将特征变为均值为0，方差为1的高斯分布

<img src="pic/image-20250922154842553.png" alt="image-20250922154842553" style="zoom:67%;" />

* 经过处理后，数据分布在原点附近；在每一个维度上是高斯分布
* 不是标准的高维高斯分布，协方差矩阵不一定是单位阵
* 斜着的高斯分布
* 数据标准化的优点：归纳偏好2成立，不同的维度是平等的
* 数据标准化的缺点：数据经处理后，范围不再具有物理含义，可解释性损失

**Distance Selection**

* 模型的配置：距离怎么选？

<img src="pic/image-20250922155344950.png" alt="image-20250922155344950" style="zoom:67%;" />

* 搜索中，使用 Cosine Distance
* 城市规划中，需要直来直去的距离，使用 $p=1$ 的 Minkowski Distance
* 马氏距离 Mahalanobis Distance，加一个正定矩阵 $M$
  *  $M$ 是单位矩阵时，为欧氏距离；对角阵，每个特征的权重；非对角阵，各特征之间有关
  * 学习 $M$ ：度量学习

**Weighted KNN**

* 加权法，重要性采样法

<img src="pic/image-20250922155912656.png" alt="image-20250922155912656" style="zoom:67%;" />

**Nearest Centroid Classifier**

<img src="pic/image-20250922160212604.png" alt="image-20250922160212604" style="zoom:67%;" />

* 类中心：将这一类的特征向量，求出平均值，得到该类的类中心
* 最近中心方法：找到最近类中心
* k近邻和k最近中心，背后的假设一样吗？
  * 物以类聚，人以群分
  * k最近中心有另一个很强的假设：每一个类，符合以类中心为均值的高斯分布（高斯先验假设）
* 先验 vs 数据驱动，小样本学习时，需要先验较强（假设每一类都是高斯分布）
  * 数据不够，先验来凑；先验是假设、知识，可以来自物理定律
  * 先验越强，需要的数据越少

#### 1.2.1 Curse of Fimensionality（不要求）

维度灾难，维度诅咒

<img src="pic/image-20250922160746185.png" alt="image-20250922160746185" style="zoom:67%;" />

* KNN
  * $O(nd)$
  * $n >> 2^d$ 时，使用 KD 树，$O(2^d \log n)$
* 通过学习的方法，加速

<img src="pic/image-20250922161450107.png" alt="image-20250922161450107" style="zoom:67%;" />

* $d$ 变大，$0.1^d \rightarrow 0$
* 在每个小格子里放入一个样本，需要的样本个数是 $d$ 的指数函数
* 高纬度空间中，样本是稀疏的，“局部”是很困难达到的

* 高维空间中的反直觉，维度诅咒

<img src="pic/image-20250922162315183.png" alt="image-20250922162315183" style="zoom:67%;" />

* When to use: 属性少，样本多
* 优点：信息损失较少（特征抽取的时候会有信息损失）；数据多；类别多
  * 别的方法，参数量随着类别扩展很快，而k近邻不受影响
* 缺点：推理很慢 $O(nd)$ ；高维中效果不太好（数据稀疏，很难定义“近邻”）；会受到无关属性的影响
  * 让 $n$ 变小：索引技术，构造一棵树，将 $n$ 个点切到叶子上，候选变少
  * 让 $d$ 变小：压缩技术

## 2 Linear Model

线性模型，参数化方法，对应线性函数，带有一组参数（权重、系数）

### 2.1 ==Linear Regression==

<img src="pic/image-20250922163634031.png" alt="image-20250922163634031" style="zoom:67%;" />

* 特征工程得到 $x$ ，领域的先验知识
* 机器学习不关心特征工程，关心如何从 $x$ 到 $y$

**Exploratory Data Analysis (EDA)**

* 探索式数据分析，将数据可视化，进行分析
* 数据敏感性

**Linear Regression: Hypothesis Space**

<img src="pic/image-20250922164050335.png" alt="image-20250922164050335" style="zoom:67%;" />

* 超平面
* $w \cdot x = 0$ 时，$w$ 为超平面的法向量，normal vector
* 深度学习中，一般会显式地将截距写出来

**Linear Regression: Loss Function**

<img src="pic/image-20250922164408624.png" alt="image-20250922164408624" style="zoom:67%;" />

* 损失函数，刻画与超平面的距离
* $\hat{ }$ 表示估计值

**Linear Regression: Analytical Solution**

<img src="pic/image-20250922164556391.png" alt="image-20250922164556391" style="zoom:67%;" />

* 向量范数的定义，二次型
* 最小化：二次型为 $w$ 的函数，对 $w$ 求导

<img src="pic/image-20250922164959998.png" alt="image-20250922164959998" style="zoom:67%;" />

<img src="pic/image-20250922165008356.png" alt="image-20250922165008356" style="zoom:67%;" />

* 求解：立方复杂度

#### 2.1.1 ==Optimization==

* 希望假设函数：连续，光滑，可导

**Gradient**

<img src="pic/image-20250922165221118.png" alt="image-20250922165221118" style="zoom:67%;" />

* 梯度定义：$\mathcal{L}$ 目标函数，$w$ 是 $d$ 维向量；每一维度求偏导 $g_i$ ，得到向量 $g$

<img src="pic/image-20250922165400345.png" alt="image-20250922165400345" style="zoom:67%;" />

* 梯度下降：$w - \eta g$
* 一次泰勒展开，梯度下降只考虑了函数的一阶近似，一阶方法

**Gradient Descent (GD)** 梯度下降

<img src="pic/image-20250922165656023.png" alt="image-20250922165656023" style="zoom:67%;" />

* 超参数：学习步长，学习率 $\eta$
  * 学习率一般设置为先大后小

* 收敛速度，收敛速率：对于凸函数来说，理论收敛速率为 $O(1 / \sqrt{T})$ ，经过 $T$ 次迭代，误差变为 $1 / \sqrt{T}$

**Stochastic Gradient Descent (SGD)**

* 随机选择 $m$ 条样本，计算梯度
* 复杂度 $O(dmT)$ ，受大数据的规模的影响较小
* 鞍点处的梯度为0，在梯度下降时无法逃出，使用随机梯度下降可以逃离鞍点（附件有变化的）

#### 2.1.2 Statistical View: Maximum Likelihood Estimation

为什么使用平方误差损失函数？

**Likelihood in Parametric Models**

<img src="pic/image-20250929153300463.png" alt="image-20250929153300463" style="zoom:67%;" />

* 生成式人工智能：参数 $\theta$ 已知，从中采样

<img src="pic/image-20250929153358339.png" alt="image-20250929153358339" style="zoom:67%;" />

* 似然函数，对数似然函数

**Maximum Likelihood Estimation (MLE)** 最大似然函数

<img src="pic/image-20250929153515134.png" alt="image-20250929153515134" style="zoom:67%;" />

* 做分布假设，将似然函数转换为 $\theta$ 的函数
* 损失函数与分布函数一一对应

**Linear Regression: Statistical View**

<img src="pic/image-20250929153858422.png" alt="image-20250929153858422" style="zoom:67%;" />

* $p(x) = \Sigma_y p(x,y) = \Sigma_y p(x ~|~ y) p(y)$
* 判别式模型：不建模 $p(x)$ ，使用经验分布，假设 $p(x) = \frac{1}{n}$
* 生成式模型：建模 $x$ 的边缘分布 $p(x)$

<img src="pic/image-20250929154108111.png" alt="image-20250929154108111" style="zoom:67%;" />

<img src="pic/image-20250929154116521.png" alt="image-20250929154116521" style="zoom:67%;" />

* 做分布假设：高斯噪声假设
* 分布假设是对于模型的偏好

* 线性回归：用线性函数表示条件期望（回归函数）

<img src="pic/image-20250929154540987.png" alt="image-20250929154540987" style="zoom:67%;" />

<img src="pic/image-20250929154549601.png" alt="image-20250929154549601" style="zoom:67%;" />

* 最大似然估计 -> 线性回归
  * 过程中做的假设：高斯噪声假设，独立同分布假设，判别式模型假设，线性假设

<img src="pic/image-20250929160241233.png" alt="image-20250929160241233" style="zoom:67%;" />

### 2.2 ==Nonlinearization==

AI 中建模非线性的两种方法：基函数、局部加权

**Basis Function** 基函数

<img src="pic/image-20250929155513721.png" alt="image-20250929155513721" style="zoom:67%;" />

* 特征映射 Feature map，将 $x$ 的特征空间 映射到 新的 $z$ 的特征空间
* 镜像基函数 Radial basis functions (RBF)
  * 基于高斯分布构造的，d个高斯分布构成了一个坐标系
  * 衡量该点，落在哪个高斯分布中
* 对于 $x$ 的坐标系变换

<img src="pic/image-20250929155716394.png" alt="image-20250929155716394" style="zoom:67%;" />

* 仍然是线性模型
  * 对于参数 $w$ 来说是线性的
  * 对于输入 $x$ 是非线性的
  * 仍然简单
* 基函数 -> 多层感知机，卷积神经网络

**Local Weighting** 局部加权线性回归

<img src="pic/image-20250929160104110.png" alt="image-20250929160104110" style="zoom:67%;" />

* 局部化，微元法
* 局部加权线性回归 -> 注意力

<img src="pic/image-20250929160342137.png" alt="image-20250929160342137" style="zoom:67%;" />

<img src="pic/image-20250929160328868.png" alt="image-20250929160328868" style="zoom:67%;" />

* A：正确，非参数化模型是没有参数需要学习的模型，K近邻是的
* B：正确，对于线性模型来说，是由全局极值的。有全局极值存在时，问题是凸的，梯度下降是能找到的
* C：错误。
  * SGD比GD单步更快
  * 不需要更多迭代。SGD更容易跳出局部极值，迭代次数取决于原本的问题是什么，问题是凸的，GD更快，问题不是凸的，SGD更快。
  * SGD收敛时间较短。
* D：正确

### 2.3 ==Regularization==

正则化，规范化

#### 2.3.1 ==L1 and L2 Norm==

* 假设空间过大时，会发生过拟合
* 过拟合的原因：训练样本不够，在很大的空间中，某些区域没有样本
* 怎么避免过拟合？增加数据；减少基函数（特征个数，超参数选择问题）
* 多项式函数过拟合原因：多项式函数是全局函数
* 希望：系数较小，范数较小，引入范数

**Linear Regression: L2-Regularization**

<img src="pic/image-20250929161921187.png" alt="image-20250929161921187" style="zoom:67%;" />

* $||w||$ 在几何上的意义，是一个球。$\lambda$ 越大，球的半径越小

* 二范数正则化线性回归，岭回归
* 可以避免过拟合
* 在学习过程中使用正则化，减小参数范围

<img src="pic/image-20250929162355194.png" alt="image-20250929162355194" style="zoom:67%;" />

* 正则化将数值求解问题，从病态定义的问题变为良定义的问题

**Linear Regression: L1-Regularization**

<img src="pic/image-20250929162430087.png" alt="image-20250929162430087" style="zoom:67%;" />

* 一范数正则化线性回归，套索回归 lasso regression

* 菱形
* 线性回归的等值线是椭圆
* 菱形与椭圆的交点可能在坐标轴上 -> 稀疏解

<img src="pic/image-20250929162756905.png" alt="image-20250929162756905" style="zoom:67%;" />

* 菱形，是零范数的凸包 -> 一范数
* 半径变小，正则化强度变强，假设空间变小，更不容易过拟合，可能欠拟合

<img src="pic/image-20250929163226248.png" alt="image-20250929163226248" style="zoom:67%;" />

* 特征选择：在正则化的过程中，有一些特征非零，有些特征归零了
* 一范数正则化具有特征选择的能力，选出重要的特征，稀疏解。对应深度学习中，神经元的裁剪
* 二范数正则化，进行 weight decay

**Convex Function** 凸函数

**Subgradient** 次梯度

* 凸性和函数是否可导没有什么联系
* 有些函数，在一些点没有梯度，但是函数本身是凸的

<img src="pic/image-20250929163830537.png" alt="image-20250929163830537" style="zoom:67%;" />

* 次梯度下降：沿着在一点，在函数图像下方的线（次梯度）
* 次梯度下降的数学性质与梯度下降是一样的
* 可以使用次梯度下降，求解一范数正则化线性回归

**Subgradient Descent**

<img src="pic/image-20250929164203827.png" alt="image-20250929164203827" style="zoom:67%;" />

#### 2.3.2 Statistical View: Maximum a Posteriori Estimation

正则化的统计含义

<img src="pic/image-20250929164424737.png" alt="image-20250929164424737" style="zoom:67%;" />

* 贝叶斯法则
* 后验 = 先验 * 似然
  * 数据集 $D$ 较小时，先验更强；数据集较大时，先验较弱

**Maximum A Posteriori Estimation (MAP)**

<img src="pic/image-20250929164724866.png" alt="image-20250929164724866" style="zoom:67%;" />

* 最大后验估计，包含了最大似然估计与最大先验
* 高斯噪声假设
  * 初始时，$w=0$ ，所有的特征都没有用
  * 协方差矩阵是对角阵，不同方向上的特征是一样重要的

<img src="pic/image-20250929165153778.png" alt="image-20250929165153778" style="zoom:67%;" />

* 对于输入的特征 $x$ ，引入基函数，转换特征函数
* 高斯噪声，平方误差损失函数
* 高斯先验，二范数正则化；拉普拉斯先验，一范数正则化
* 最重要的问题：假设函数是什么？

<img src="pic/image-20250929165515846.png" alt="image-20250929165515846" style="zoom:67%;" />

* A：正确。一范数正则化更容易获得稀疏解。稀疏解可以用于神经网络的剪枝
* B：错误。可以降低测试误差，避免过拟合。但是加入正则化，不能降低训练误差，正则化较强时，假设空间较小，很难找到一个假设，在训练集上训练误差较小。
* C：正确
* D：正确

### 2.4 ==Linear Classification==

线性分类

#### 2.4.1 ==Logistic Regression==

**Regression to Classification**

<img src="pic/image-20251013152713621.png" alt="image-20251013152713621" style="zoom:67%;" />

* 平方误差损失函数
* 阶跃函数 -> 激活函数的思想

<img src="pic/image-20251013152829152.png" alt="image-20251013152829152" style="zoom:67%;" />

* 0/1损失函数，对于分类问题来说更合理
* 平方误差损失函数容易对误差产生过高的估计，过于强调某几个错误
* 针对 y=1 这一类的图像

**Logistic Regression: Sigmoid Function**

<img src="pic/image-20251013153253611.png" alt="image-20251013153253611" style="zoom:67%;" />

* 阶跃函数的问题：不可导、导数为0，梯度下降、随机梯度下降不可用
* Sigmoid Function：阶跃函数的连续的、可导的、松弛的版本
* 用 $\sigma(h(x))$ 来逼近 $p(y=1|x)$
  * 其中 $h(x)$ 为 $x$ 的线性函数
  * 加上 $\sigma$ 激活（假设空间变了）
  * 概率中的参数化方法，参数化模型：引入一组带有参数的模型，用参数化模型的结果来代替概率
  * 这种代替是否会产生误差？ 
    * $p(y=1|x)$ 这个概率在现实中客观存在，但难以计算
    * 用参数化表示，会有误差

**Logistic Regression: Loss Function**

* 平方损失函数不好

**Logistic Regression: Statistical View**

<img src="pic/image-20251013154719799.png" alt="image-20251013154719799" style="zoom:67%;" />

* 伯努利分布假设
* 最大似然估计 MLE
  * $n$ 条样本
  * 蓝色框中的式子，等价于一个 if case

**Logistic Regression: Cross-Entropy Loss**

交叉熵损失函数

<img src="pic/image-20251013155522373.png" alt="image-20251013155522373" style="zoom:67%;" />

* 上下两个式子，是对偶的
* 交叉熵损失函数的统计含义：离散变量随机实验，最大似然估计时，最优的参数模型对应的损失函数形式
  * 分类问题，统计意义上最优的损失函数

**Logistic Regression: Regularization**

<img src="pic/image-20251013160150385.png" alt="image-20251013160150385" style="zoom:67%;" />

* 线性可分
* 线性不可分
  * 非线性可分
  * 非线性不可分

<img src="pic/image-20251013160222931.png" alt="image-20251013160222931" style="zoom:67%;" />

* 凸函数可能有很多解（弱凸），引入正则化（二次函数强凸），解决罗吉斯特回归的多解问题

<img src="pic/image-20251013160610097.png" alt="image-20251013160610097" style="zoom:67%;" />

#### 2.4.2 ==Softmax Regression==

**Multiclass Classification**

<img src="pic/image-20251013160643242.png" alt="image-20251013160643242" style="zoom:67%;" />

* C-分类
* 贝叶斯决策准则：取最大值，取概率最大的那一类，从概率意义上误差最小

**Softmax Regression: Softmax Function**

<img src="pic/image-20251013160816570.png" alt="image-20251013160816570" style="zoom:67%;" />

* Softmax Regression 多类逻辑回归
* 引入激活函数：softmax function
* 用求和做归一化

**Softmax Regression: Statistical View**

<img src="pic/image-20251013161923501.png" alt="image-20251013161923501" style="zoom:67%;" />

* 一般的 MLE，是 x 和 y 的联合概率
* 判别式模型，关心条件概率（y和x的关系），不关心x自己的分布；只关心判别，不关心生成
* 写成这样的MLE，有两个假设：判别模型假设、独立同分布假设

<img src="pic/image-20251013162105260.png" alt="image-20251013162105260" style="zoom:67%;" />

* sotfmax regression，一个假设（假设是线性的）的简约模型

<img src="pic/image-20251013162320530.png" alt="image-20251013162320530" style="zoom:67%;" />

* 与两分类的区别：C个类，sigmoid换成了softmax损失函数
* 得到多分类的交叉熵损失函数

**Softmax Regression: Cross-Entropy Loss**

<img src="pic/image-20251013162451931.png" alt="image-20251013162451931" style="zoom:67%;" />

* C项之间是“或”的关系
* 表面上加在一起？有示性函数
* 如果把 $w$ 做一个平移，该损失函数值不变
  * 如果找到一组解，那么加上任意平移都是解
  * 对于机器学习来说不好，不希望有多解问题，多解意味着过拟合
  * 解决方法：使用正则化，二范数越小的模型，认为它更简单

<img src="pic/image-20251013163011998.png" alt="image-20251013163011998" style="zoom:67%;" />

* 回归：平方误差损失函数
* 分类：交叉熵损失函数

## 3 Support Vector Machine

一种依赖支持向量机做决策的算法

### 3.1 ==SupportVector Machine==

* 找到线性分类中的超平面
* 最大间隔 largest margin：对噪声的鲁棒性 most robust classifier to the noisy data

**Support Vector Machine: Margin**

<img src="pic/image-20251013164239127.png" alt="image-20251013164239127" style="zoom:67%;" />

* 绿色：间隔，$w, b$ 的函数
* 蓝色不等式：符号相同，且有1的余量

**Recall: Point-Hyperplane Distance** 点到平面的距离公式

<img src="pic/image-20251013164446733.png" alt="image-20251013164446733" style="zoom:67%;" />

**Hard-Margin Support Vector Machine**

<img src="pic/image-20251013164519917.png" alt="image-20251013164519917" style="zoom:67%;" />

<img src="pic/image-20251013164713476.png" alt="image-20251013164713476" style="zoom:67%;" />

* 线性约束二次优化问题

**Soft-Margin Support Vector Machine**

<img src="pic/image-20251013164923074.png" alt="image-20251013164923074" style="zoom:67%;" />

* 引入松弛变量 $\xi_i$ （红色、紫色部分），允许样本 < 1

<img src="pic/image-20251013165259312.png" alt="image-20251013165259312" style="zoom:67%;" />

* 拉格朗日乘子法，引入拉格朗日乘子 $C$
* 将约束放进目标函数中，更好处理

<img src="pic/image-20251013165735695.png" alt="image-20251013165735695" style="zoom:67%;" />

* 最大间隔：绿色的一项
* 松弛变量：紫色的部分，希望放水的总量尽量小
* 蓝色：希望 n 条训练样本尽量都做对，有一定防水
* 线性约束，二次优化问题

### 3.2 Optimization

#### 3.2.1 Constrained Optimization

约束优化问题

<img src="pic/image-20251020153048590.png" alt="image-20251020153048590" style="zoom: 33%;" />

**Convex Optimization** 凸优化

* 凸集、凸函数的定义

**Equality Constraints**

* 等式约束

<img src="pic/image-20251020153807178.png" alt="image-20251020153807178" style="zoom: 33%;" />

* constraint surface 约束曲面，约束在高维空间中是一个曲面
* $g(x)$ 在该曲面上的导数 $\nabla_x g(x)$，垂直于切面
* $f(x)$ 在 $x^*$ 处的导数 $\nabla_x f(x)$，也垂直于切面
* 导函数是平行向量，平行向量条件

**Lagrangian Function**

<img src="pic/image-20251020154134202.png" alt="image-20251020154134202" style="zoom:33%;" />

* 对拉格朗日函数求导，包括对 $x$ 求导和对 $\mu$ 求导
* 对 $x$ 求导，能够表示 $f$ 和 $g$ 的导数为0
* 对 $\mu$ 求导，能够表示原问题的约束
* 拉格朗日函数的驻点，是会得到原问题的一个解
* 将带约束优化问题，转换为了不带约束的优化问题（拉格朗日函数本身没有约束）

**Inequality Constraints**

* 不等式约束

<img src="pic/image-20251020154353724.png" alt="image-20251020154353724" style="zoom:33%;" />

* 如果最优解在里面，$x_B$ ，直接另 $\lambda=0$ ，相当于没有约束了，求解拉格朗日函数
* 如果最优解在边界上，$x_A$ 
  * $g(x)$ 在该曲面上的导数 $\nabla_x g(x)$，垂直于切面向外
  * $f(x)$ 在该点处的导数 $\nabla_x f(x)$，垂直于切面向内
  * 对两个函数的导数的方向有要求，表达为要求 $\lambda > 0$

**Karush-Kuhn-Tucker Conditions (KKT)**

<img src="pic/image-20251020154834233.png" alt="image-20251020154834233" style="zoom:33%;" />

* KKT条件：原始条件 + 对偶约束 + 补充条件；用来表示不等式约束时，拉格朗日函数的条件

**General Lagrangian Function**

* 从一个约束，推广到多个约束

  <img src="pic/image-20251020155132900.png" alt="image-20251020155132900" style="zoom:33%;" />

  * 原始问题：$J+K$ 个约束

* 算法

  <img src="pic/image-20251020155316260.png" alt="image-20251020155316260" style="zoom: 33%;" />

  * 约束转换为了 $j$ 个简单约束
  * 满足 KKT 条件的解 $x^*, \lambda^*, \mu^*$ ，是带约束优化问题的最优解

**Primal Problem and Dual Problem**

* 原始问题与对偶问题
  * 对偶问题：原始问题更简单的形式
  * 它们的解是等价的

<img src="pic/image-20251020155914659.png" alt="image-20251020155914659" style="zoom:33%;" />

* 原始问题（Primal Problem）:

  这就是我们最初想要解决的问题。它通常包含一个目标函数 $f(x)$ 需要最小化，以及一系列约束条件：

  - 不等式约束: $g_j(x) \le 0$
  - 等式约束: $h_k(x) = 0$

* 拉格朗日函数 (Lagrangian Function):

  为了处理这些约束，我们引入了拉格朗日乘子 $λ_j$（对应不等式约束）和 $μ_k$（对应等式约束），并将原目标函数和约束条件组合成一个新的函数 $L(x,λ,μ)$
  $$
  L(x, \lambda, \mu) = f(x) + \sum_{j=1}^{J} \lambda_j g_j(x) + \sum_{k=1}^{K} \mu_k h_k(x)
  $$

* 原始目标 (Primal Objective):

  接着，我们定义了一个新的目标函数 $\Pi(x)$，它是拉格朗日函数关于乘子 $λ$ 和 $μ$ 的最大值 
  $$
  \Pi(x) = \max_{\lambda \ge 0, \mu} L(x, \lambda, \mu)
  $$
  这一步非常巧妙。可以想一下：

  - 如果某个 $x$ **不满足**原始约束（例如 $g_j(x) > 0$），那么我们可以把对应的 $\lambda_j$ 设为 $+\infty$，这会导致 $\Pi(x)$ 也变成 $+\infty$
    - 如果不满足条件，会出现最小化最大值（无穷）的情况，不合理
  - 如果 $x$ **满足**所有原始约束（即 $g_j(x) \le 0$ 且 $h_k(x)=0$），为了最大化 $L$，所有 $\lambda_j$ 都会被设为0，$\mu_k h_k(x)$ 项也为0。此时，$\Pi(x) = f(x)$

  因此，最小化 $\Pi(x)$ 就等价于在满足约束的条件下最小化 $f(x)$。这就证明了**最小化原始目标等价于求解原始问题**

<img src="pic/image-20251020160002805.png" alt="image-20251020160002805" style="zoom:33%;" />

* 极小极大定理

* 弱对偶性：对偶函数的最大值 $\max_{\substack{\lambda \in \mathbb{R}^J \\ \mu \in \mathbb{R}^K}} \Gamma(\lambda, \mu)$ $\leq$ 原始问题的最小值 $\min_{x \in \mathbb{R}^d} \Pi(x)$

* 如果等号成立，求解原问题等价于求解对偶问题

  * 代价

* 什么时候等号成立？原问题是凸问题时，等号成立；原问题非凸时，严格 <

* 对偶目标 (Dual Objective):

  与先对 $λ,μ$ 求最大值不同，我们先对原始变量 $x$ 求最小值，定义了对偶目标函数 $\Gamma(\lambda, \mu)$
  $$
  \Gamma(\lambda, \mu) = \min_{x \in \mathbb{R}^d} L(x, \lambda, \mu)
  $$
  这个函数是关于拉格朗日乘子 $λ$ 和 $μ$ 的函数

* 对偶问题 (Dual Problem):

  对偶问题就是去最大化这个对偶目标函数 $\Gamma(\lambda, \mu)$，同时要满足乘子的约束（不等式约束对应的 $λ_j$ 必须大于等于0）
  $$
  \max_{\lambda \ge 0, \mu} \Gamma(\lambda, \mu)
  $$

* 弱对偶性 (Weak Duality):

  一个普适的定理是，对偶问题的最优解总是小于或等于原始问题的最优解
  $$
  \max_{\lambda, \mu} \Gamma(\lambda, \mu) \le \min_x \Pi(x)
  $$
  这意味着，对偶问题的解为原始问题提供了一个下界。

* 对偶问题是凸优化:

  一个非常重要的性质是：无论原始问题是不是凸的，对偶目标函数 $\Gamma(\lambda, \mu)$ 总是凹函数。因此，最大化 $\Gamma$ (即最小化 $-\Gamma$) 是一个凸优化问题，通常更容易求解。

<img src="pic/image-20251020163626258.png" alt="image-20251020163626258" style="zoom:33%;" />

* 定义对偶函数：要计算 $\Gamma(\lambda, \mu) = \min_x L(x, \lambda, \mu)$，通常的做法是对 $L$ 求关于 $x$ 的梯度并令其为0，即 $\nabla_x L = 0$ 。从这个方程中解出 $x$（表示为 $\lambda$ 和 $\mu$ 的函数），然后代回到 $L$ 中，就得到了对偶函数 $\Gamma$ 的表达式。

#### 3.2.2 ==Dual Problem: Lagrangian Method==

**Soft-SVM: Dual Problem**

<img src="pic/image-20251020164308406.png" alt="image-20251020164308406" style="zoom:33%;" />

<img src="pic/image-20251020164419639.png" alt="image-20251020164419639" style="zoom:33%;" />

* 将这几个等式带入（没有消掉的约束，都带入），写到目标函数中，得到

<img src="pic/image-20251020164614313.png" alt="image-20251020164614313" style="zoom:33%;" />

* 关于自变量 $\alpha$ ，约束是bounding box约束、等式约束；计算方便
* SMO方法，更高效的针对专门问题的定制算法

<img src="pic/image-20251020165337845.png" alt="image-20251020165337845" style="zoom:33%;" />

* 支持向量，有稀疏解，推理速度快

<img src="pic/image-20251020165733800.png" alt="image-20251020165733800" style="zoom:33%;" />

* 支持向量机的求解，比线性模型复杂，能否用简单的方法求解？

<img src="pic/image-20251020165818053.png" alt="image-20251020165818053" style="zoom: 67%;" />

* A：错误。$C=0$ ，说明不加约束，放水变量可以任意大，支持向量机的一种退化形式
* B：正确。0，在超平面上
* D：正确。$\xi_i$ 越大，放水更多，置信度更低

#### 3.2.3 ==Primal Problem: Stochastic Gradient Descent==

**Soft-SVM: Primal Problem**  原始问题

<img src="pic/image-20251020182832731.png" alt="image-20251020182832731" style="zoom:33%;" />

* 二次优化问题，理论上可以调软件包来做，但是复杂度正比于 $(d+N+1)^2$ ；大数据 or 参数量较大时，难以接收

* 如果不带约束，就可以调用随机梯度下降 SGD
  * 优势：逃离鞍点、快、好实现

<img src="pic/image-20251020183343513.png" alt="image-20251020183343513" style="zoom:33%;" />

* 消掉 $\xi_i$ ， $\xi_i$ 的最优解是 $\text{max} \{0, 1 - y_i(w \cdot x_i + b)\}$ ，转换为不带约束的优化问题
* 合页损失函数 Hinge loss

<img src="pic/image-20251020183754524.png" alt="image-20251020183754524" style="zoom:33%;" />

* 最小化 01 损失函数的上界

<img src="pic/image-20251020184110687.png" alt="image-20251020184110687" style="zoom:33%;" />

* 现在的支持向量机是一个强凸函数
* 优化和泛化的孪生视角

<img src="pic/image-20251020193625816.png" alt="image-20251020193625816" style="zoom:33%;" />

### 3.3 Kernel Method

**Basis Function**

* 使用基函数，将特征空间映射到新的特征空间
* 将线性模型作用在新的特征空间上
* 基函数的优点：可解释性

**Kernel Function** 核函数

<img src="pic/image-20251027153343133.png" alt="image-20251027153343133" style="zoom: 33%;" />

* 几何含义：任意两个特征 $x_1$，$x_2$，将这两个特征通过基函数，映射到新的空间中，算内积，得到距离（相似度）
  * 核函数与基函数的关系：核函数是基函数映射到高维空间后结果的内积
  * 基函数：显式；核函数：隐式
* 核函数是一种用于计算两个向量在某个（可能非常高维甚至无限维的）特征空间中内积的函数
* 核函数 $k(x_1, x_2)$ 的巧妙之处在于，它允许我们直接计算出 $\Phi(x_1) \cdot \Phi(x_2)$ 的值，而完全不需要知道（或计算）高维特征向量 $\Phi(x_1)$ 和 $\Phi(x_2)$ 的具体形式。这种方法被称为“核技巧”（Kernel Trick）
* 使用核函数，不需要对数据做向量化了

**Polynomial Kernel**

<img src="pic/image-20251027153818043.png" alt="image-20251027153818043" style="zoom:33%;" />

* 多项式基函数与多项式核函数一一对应
* 二次特征：特征交叉，算任意两个特征（如 $x_i, x_j$）之间的相似度，应用于推荐系统
  * 缺点：复杂度较高，二次

<img src="pic/image-20251027153938362.png" alt="image-20251027153938362" style="zoom:33%;" />

<img src="pic/image-20251027154050354.png" alt="image-20251027154050354" style="zoom:33%;" />

* 而核函数的计算复杂度，仍然是线性的

**Radial Basis Function Kernel (RBF)** 镜像基函数核函数

<img src="pic/image-20251027154351750.png" alt="image-20251027154351750" style="zoom:33%;" />

* 也叫高斯核函数
* 超参数 $\sigma$ ：标准差，带宽参数
  * 技巧：统计思想，取样本中的中位数

**Kernel Functions on Vector Data**

<img src="pic/image-20251027155133742.png" alt="image-20251027155133742" style="zoom:33%;" />

* 常见的核函数：线性核、多项式核、高斯核
* 使用正则化思想，限制没有用的特征
* 核函数的特点：从核函数 $k_1, k_2$，可以构造新的核函数
  * 两个核函数相乘，对应于它们的基函数的外积
  * 两个核函数相加，等价于基函数的连接
* 基函数和核函数是等价的
  * 何时选择使用基函数，何时选择核函数？哪个更好表达用哪个
  * 有时，“距离”很好定义，但是特征、特征的内积不太好定义，此时直接使用距离定义核函数
  * 使用核函数，不需要对数据做向量化了，更简单更灵活

**Kernel Matrix**

<img src="pic/image-20251027160204506.png" alt="image-20251027160204506" style="zoom:33%;" />

* Mercer定理：如果核矩阵是半正定矩阵，则核函数的定义合法
* 多个核函数的线性组合（权重大于等于零），都是核函数
* 对核函数进行分解：特征向量 -> 基函数；特征值 -> 基函数的重要性

#### 3.3.1 Kernel SVM

<img src="pic/image-20251027160547105.png" alt="image-20251027160547105" style="zoom:33%;" />

<img src="pic/image-20251027160559852.png" alt="image-20251027160559852" style="zoom:33%;" />

* 对偶形式，只依赖于核函数
* 不一定需要知道数据的特征向量，只要数据之间的核函数就行

**Kernel SVM vs.Weighted KNN**

<img src="pic/image-20251027160953542.png" alt="image-20251027160953542" style="zoom:33%;" />

* SVM：半参数化方法

* K近邻：非参数化方法

<img src="pic/image-20251027161335673.png" alt="image-20251027161335673" style="zoom:50%;" />

A. Soft-SVM对偶形式中的拉格朗日乘子 $\alpha_i \neq 0$ 时，对应的数据点 $(x_i, y_i)$ 为支持向量

- 这是正确的
- 在Soft-SVM的KKT条件中，$\alpha_i \neq 0$ 的数据点被称为支持向量（Support Vectors, SVs）。这些点是对最终决策边界起决定性作用的关键样本，它们通常是那些在间隔边界上或在间隔内部（被错误分类或在软间隔容忍范围内）的点。

B. Soft-SVM对偶问题的最优解仅与支持向量有关

- 这是正确的
- Soft-SVM对偶问题的解是 $\alpha = (\alpha_1, ..., \alpha_n)$。通过这个解，我们可以计算出原始问题的解 $w$ 。$w$ 的计算公式为 $w = \sum_{i=1}^n \alpha_i y_i x_i$ 6666。由于非支持向量对应的 $\alpha_i = 0$，这个求和实际上只在 $\alpha_i \neq 0$（即支持向量）的索引上进行。因此，最优的决策边界（由 $w$ 和 $b$ 决定）仅仅由支持向量所决定。

C. 引入核函数的目的在于将数据映射到新的特征空间，使得数据更易线性可分

- 这是正确的
- 现实中很多数据在原始输入空间（Input Space）中并不是线性可分的。核方法（Kernel Method）通过一个**基函数 $\Phi$** 将数据从原始空间 $\mathcal{X}$ 映射到一个高维（甚至无限维）的特征空间 $\mathcal{Z}$。其目的就是期望数据在新的特征空间 $\mathcal{Z}$ 中变得线性可分（或更容易线性可分），这样就可以在高维空间中使用线性分类器（如SVM）来解决原始空间中的非线性问题。

D. 两个核函数的任意线性组合 $\gamma_1 k_1 + \gamma_2 k_2$ 仍是核函数

- 这是错误的
- 根据**Mercer定理**，一个函数 $k$ 能作为核函数，其对应的核矩阵 $K$ 必须是半正定的（$K \ge 0$） 
- 如果 $k_1$ 和 $k_2$ 是核函数，它们对应的核矩阵 $K_1$ 和 $K_2$ 都是半正定的。要使它们的线性组合 $\gamma_1 K_1 + \gamma_2 K_2$ 仍然是半正定的，必须要求系数 $\gamma_1$ 和 $\gamma_2$ 是**非负**的（即 $\gamma_1, \gamma_2 \ge 0$）。
- 题目中的“任意线性组合”意味着 $\gamma_1, \gamma_2$ 可以取负数。如果 $\gamma_1, \gamma_2$ 为负数，则不能保证 $\gamma_1 K_1 + \gamma_2 K_2$ 仍然是半正定的。因此，这个说法是错误的。

#### 3.3.2 Representer Theorem



## 4 Learning Theory

### 4.1 Probably Approximately Correct (PAC)

概率近似正确

**Machine Learning: Statistical View**

<img src="pic/image-20251027162308826.png" alt="image-20251027162308826" style="zoom:33%;" />

* 独立同分布假设
* 有限样本假设：$n$ 条样本，作为数据集

**IID and OOD**

<img src="pic/image-20251027162515424.png" alt="image-20251027162515424" style="zoom:33%;" />

* OOD：out-of-distribution
* 未来样本与训练样本的关系：独立同分布IID or 非独立同分布OOD？

* 大模型研究：是否能泛化到 OOD 数据上？目前没有特别严格的理论保证

**Generalization**

* Learning $\neq$ Fitting
* 学习不仅仅是拟合
* 希望有泛化能力 Generalization

<img src="pic/image-20251027163143704.png" alt="image-20251027163143704" style="zoom:33%;" />

* 本讲目标：推导出该曲线背后的数学公式

**Expected Error vs. Empirical Error**

<img src="pic/image-20251027163545088.png" alt="image-20251027163545088" style="zoom:33%;" />

* **期望误差 Expected Error**，定义在分布 $D$ 上
* 泛化：期望误差小
* 分布 $D$ 未知，期望误差有定义，但无法计算

<img src="pic/image-20251027163713256.png" alt="image-20251027163713256" style="zoom:33%;" />

* **经验误差 Empirical Error**：随机变量的实例化过程，定义在数据集 $D_n$ 上
* 只有经验误差是可以计算的，期望误差是无法计算的
* 训练误差、验证误差、测试误差
  * 都是经验误差，都是在数据集上计算的
  * 其中，测试误差是为了观察、逼近期望误差
* 经验误差的期望是期望误差，经验误差是期望误差的无偏估计
* **贝叶斯误差 Bayes error**
  * 基于期望误差定义的
  * 可测度的函数 $h$ 中，找到一个函数，使得期望误差最小 -> 最小误差
    * 在所有可能的（可测量的）假设（hypothesis）$h$ 中，所能达到的最小期望误差
  * 贝叶斯误差，可以由贝叶斯决策公式得到，选择条件概率最大的（最优贝叶斯决策）
  * 在学习理论中，贝叶斯误差代表了给定数据分布的固有噪声或模糊性所导致的不可约减的误差（Irreducible error）

**Bias-Variance Decomposition**

* 偏差-方差分解

<img src="pic/image-20251027164919406.png" alt="image-20251027164919406" style="zoom: 50%;" />

* 使用平方误差作为损失函数的回归问题中，期望误差可以写成：不确定性+偏差^2+方差
* 数据集 $D$ 也有随机性，不同的数据集训练出来的模型不一样，$h_D$ 是一个估计量，可以对 $h_D$ 求方差、期望
* 三部分含义
  1. **不可约减的误差 (Irreducible error): $Var(y|x)$** 
     - 也被称为**贝叶斯误差 (Bayes Error)** 
     - 它是由数据本身的**固有噪声**或模糊性所决定的
     - 这是任何模型都无法消除的理论最小误差
  2. **偏差 (Bias) 的平方: $Bias[h_{\mathcal{D}}(x)|x]^{2}$**
     - 它度量的是：在所有可能的训练数据集上训练出的模型的“平均预测值”（$\mathbb{E}_{\mathcal{D}}[h_{\mathcal{D}}(x)]$）与“真实最优函数”（$f^{*}(x)$）之间的差距
     - 高偏差（High Bias）意味着模型本身过于简单，无法捕捉数据的真实规律，导致**欠拟合 (Underfitting)**
  3. **方差 (Variance): $Var_{\mathcal{D}}[h_{\mathcal{D}}(x)|x]$**
     - 它度量的是：当训练数据集 $\mathcal{D}_n$ 发生变化时，模型的预测值 $h_{\mathcal{D}_n}(x)$ 自身的波动程度（即模型对训练数据的敏感度）
     - 高方差（High Variance）意味着模型过于复杂，过度拟合了训练数据中的随机噪声，导致**过拟合 (Overfitting)** 

<img src="pic/image-20251027164944365.png" alt="image-20251027164944365" style="zoom:33%;" />

* 模型复杂度 (Model complexity)  与这两类误差（偏差和方差）之间的权衡（Trade-off）
  - **低复杂度**模型（如简单线性模型）：通常具有**高偏差**和**低方差**，导致欠拟合
  - **高复杂度**模型（如高阶多项式或深度神经网络）：通常具有**低偏差**和**高方差**，导致过拟合
* 机器学习的目标就是在这两者之间找到一个“最佳拟合”（Best Fit），选择一个合适的模型复杂度，使得偏差的平方和方差之和最小 ，从而获得最低的（除贝叶斯误差外的）总泛化误差。

**Approximation Error vs. Estimation Error**  估计误差、近似误差

<img src="pic/image-20251027165426756.png" alt="image-20251027165426756" style="zoom:33%;" />

* 大数据：减小估计误差 Approximation Error
* 大模型：减小近似误差 Estimation Error

### 4.2 Probability Basics



### 4.3 ==Generalization Bound for Finite Hypothesis Space==



### 4.4 Generalization Bound for Infinite Hypothesis Space

#### 4.4.1 ==Rademacher Complexity==



#### 4.4.2 Growth Function



#### 4.4.3 Vapnik-Chervonenkis Dimension



### 4.5 Generalization Bound for Linear Models








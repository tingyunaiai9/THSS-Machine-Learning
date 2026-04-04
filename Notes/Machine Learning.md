# Machine Learning

> [李天笑](https://tingyunaiai9.github.io/)  软件33  litianxiao05@163.com  2025秋

## 1 Introduction

### 1.1 Machine Learning

* 机器学习程序：一组程序，驱动计算机从数据中进行学习
* 三要素：任务（Task T）、性能（Performance P）、经验（Experience E）
* 基础：计算科学、统计学
* 深度学习：将非结构化数据（图像、视频、词），变成向量，变成向量后可以使用统计学习
  * 深度学习也叫表征学习
  * 深度学习与统计学习的区别
  

#### 1.1.1 ==The Framework==

> 定义：机器学习通过算法（Algorithm $\mathcal{A}$）在假设空间（Hypothesis Space $\mathcal{H}$）中寻找一个假设 $h$，使其最接近未知的目标函数 $f: \mathcal{X} \rightarrow \mathcal{Y}$ 

**An Example: Spam Filtering**

* 将特征转换为向量的两种方法
  * 特称抽取：手工
  * 特称学习：机器学习


**Components of Learning**

<img src="pic/image-20250915155328970.png" alt="image-20250915155328970" style="zoom: 67%;" />

* 机器学习三要素：假设函数、损失函数、优化问题（训练目标）
* 学习算法 learning algorithm $\mathcal{A}$ ：找到最好的假设 $h$ ，逼近未知的目标函数 $f$ ，与目标函数尽量一致

<img src="pic/image-20250915160545308.png" alt="image-20250915160545308" style="zoom:67%;" />

* 收集 $n$ 条数据（训练数据）
  * 实验设计，需要收集特定的数据
* 假设函数形式：假设空间 hypothesis space $\mathcal{H}$
  * 假设空间一定是假的，与目标函数 $f$ 的距离？靠理解决定
  * 将先验知识，放到假设空间的选择上来

**Hypothesis Space**

* 假设空间，候选函数族
* 参数化：将假设写为具体的参数形式 $h_{\theta}(x)$ ，$x$ 为输入，$\theta$ 为参数
* 带有参数的模型统称为参数化模型
* 希望假设空间有 regularity 正则性：Continuity 连续性、Smoothness 光滑性、Simplicity 简单性

**Loss Function**

<img src="./pic/image-20251226143711098.png" alt="image-20251226143711098" style="zoom:33%;" />

* 损失函数，衡量 $h(x)$ 和 $y$ 之间的误差，非负
* 统计学习：如何定义更好的损失函数？让优化问题找到的 $h$ 与 $f$ 尽量一致
* 深度学习：解决假设空间的问题，逐层累加，对不同的函数进行累加，深度神经网络能表达复合的、非线性的复杂函数

**Machine Learning Paradigms**

* 机器学习的三大范式：监督学习、无监督学习、强化学习

<img src="pic/image-20250915161247948.png" alt="image-20250915161247948" style="zoom:67%;" />

* 监督学习：样本的 $y$ 给定，在样本量足够大时模型性能很接近贝叶斯错误
  * 分类 Classification：监督 + 离散
  * 回归 Regression：监督 + 连续
* 无监督学习：样本的 $y$ 未知，不标数据；学习数据的内在关系；假设选取非常重要；对于深度学习，嵌入一般比聚类好
  * 聚类 Clustering：无监督 + 离散
  * 嵌入 Embedding：无监督 + 连续；非结构化数据变换为向量
* 半监督学习：一部分样本的 $y$ 知道
* 自监督学习 self-supervised learning：介于监督学习和无监督学习中间，数据的关系本身存在于数据中，不需要人工表述
  * 监督学习 successful but expensive，代价太大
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
  * 超参数无处不在：对于线性空间来说，线性空间的维度就是超参数
  * 超参数是学习模型自己不能学会的，需要人手工去调的；参数是模型可学习的

**Components of Learning**

<img src="pic/image-20250915164820263.png" alt="image-20250915164820263" style="zoom:67%;" />

* 将红色框中的部分，重复多次，得到多个模型的实例，进行比较

**Training and Test Data**

<img src="./pic/image-20251226150914914.png" alt="image-20251226150914914" style="zoom:33%;" />

* 数据：训练集 + 验证集 + 测试集
  * 避免测试集调参！
  * 离线数据：训练数据 + 验证数据
  * 在线数据：测试数据，在模型真正部署之后，才会遇到的

**Cross Validation**

* k折交叉验证，结果取平均，结果方差更小
  * 特殊情况：留一交叉验证，$N$ 条数据，$N-1$ 用于训练，1 用于验证，使用于数据量很小的时候
* 前面的方法可能会造成数据的浪费，有的数据没有被用于训练

<img src="./pic/image-20251226151116523.png" alt="image-20251226151116523" style="zoom:33%;" />

* 选择算法，配置超参数，在训练集上训练，在验证集上验证

<img src="./pic/image-20251226151252200.png" alt="image-20251226151252200" style="zoom:33%;" />

* 复杂度极大

<img src="./pic/image-20251226151632769.png" alt="image-20251226151632769" style="zoom:33%;" />

### 1.2 K-Nearest Neighbors (KNN)

K-近邻

**Nearest-Neighbor（1NN）**

<img src="./pic/image-20251226151840713.png" alt="image-20251226151840713" style="zoom:33%;" />

* 基础：距离函数的定义，欧式距离

**K-Nearest Neighbors (KNN)**

<img src="./pic/image-20251226151941142.png" alt="image-20251226151941142" style="zoom:33%;" />

* 找到 $x$ 的 $k$ 个邻居，做最大投票，得到 $x$ 的类
  * $O(nd)$
  * $n >> 2^d$ 时，使用 KD 树，$O(2^d \log n)$
* 度量标准：什么是相似、相关？涉及到大量的度量函数，综合考虑
* 非参数化方法  Nonparametric：模型没有参数

<img src="./pic/image-20251226152344858.png" alt="image-20251226152344858" style="zoom:33%;" />

* KNN的理论性质
  * $n \rightarrow \infin$ 时，误差不大于两倍的贝叶斯误差
  * 贝叶斯误差：最优的学习器的误差

* 优势：样本越多 $n$ 越大，模型能力越强
* 超参数：$k$
* 决策面不一定连续

**The Effect of K**

* $k$ 过小，过拟合，有些数据点只是噪声，不应该影响决策面
* $k$ 过大，会学到一个过于光滑的决策面，欠拟合

<img src="pic/image-20250922153805866.png" alt="image-20250922153805866" style="zoom:67%;" />

* $k$ 越小，训练误差越小；测试误差为U型曲线
* 注意不要在测试集上调参！调参时使用验证误差，在验证集上调参
* 实际使用中，$k$ 一般取7，9，10，11左右

**KNN: Inductive Bias**

* 归纳偏好1：在空间中相近的数据点，有相似的标签
  * 该假设不一定都成立
* 归纳偏好2：认为所有维度是平等的
  * 算欧氏距离时，每一个维度上没有加权 -> 标准化 Normalization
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

* Cosine Distance：搜索中，使用 Cosine Distance
* Minkowski Distance：城市规划中，需要直来直去的距离，使用 $p=1$ 的 Minkowski Distance
* Mahalanobis Distance：马氏距离 Mahalanobis Distance，加一个正定矩阵 $M$
  *  $M$ 是单位矩阵时，为欧氏距离；对角阵，每个特征的权重；非对角阵，各特征之间有关
  * 学习 $M$ ：度量学习，目标为学习一个新的距离函数；与特征学习是对称的问题

**Weighted KNN**

* 加权法，重要性采样法

<img src="pic/image-20250922155912656.png" alt="image-20250922155912656" style="zoom:67%;" />

* 距离近的邻居权重大，距离远的邻居权重小

**Nearest Centroid Classifier**

<img src="pic/image-20250922160212604.png" alt="image-20250922160212604" style="zoom:67%;" />

* 类中心：将这一类的特征向量，求出平均值，得到该类的类中心
* 最近中心方法：找到最近类中心
* k近邻法和k最近中心法，背后的假设一样吗？
  * 相似：物以类聚，人以群分
  * k最近中心法有另一个很强的假设：每一个类，符合以类中心为均值的高斯分布（高斯先验假设）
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
* 优点：可以学习复杂的分布；信息损失较少（特征抽取的时候会有信息损失）；数据多；类别多
  * 支持large类别：别的方法，参数量随着类别扩展很快，而k近邻不受影响
* 缺点：推理很慢 $O(nd)$ ；高维中效果不太好（数据稀疏，很难定义“近邻”）；会受到无关属性的影响
  * 让 $n$ 变小：索引技术，构造一棵树，将 $n$ 个点切到叶子上，候选变少
  * 让 $d$ 变小：压缩技术

## 2 Linear Model

线性模型，参数化方法，对应线性函数，带有一组参数（权重、系数）

### 2.1 ==Linear Regression==

<img src="pic/image-20250922163634031.png" alt="image-20250922163634031" style="zoom:67%;" />

* 特征工程：得到 $x$ ，需要领域的先验知识
* 机器学习不关心特征工程，关心如何从 $x$ 到 $y$

**Exploratory Data Analysis (EDA)**

* 探索式数据分析，将数据可视化，进行分析
* 数据敏感性

**Linear Regression: Hypothesis Space**

<img src="pic/image-20250922164050335.png" alt="image-20250922164050335" style="zoom:67%;" />

* 超平面，$d$ 维空间中所有可能的超平面
* $w \cdot x = 0$ 时，$w$ 为超平面的法向量，normal vector
* 深度学习中，一般会显式地将截距 $w_0$ 写出来

**Linear Regression: Loss Function**

<img src="pic/image-20250922164408624.png" alt="image-20250922164408624" style="zoom:67%;" />

* 损失函数，刻画样本与超平面的距离
* $\hat{ }$ 表示估计值，在 $n$ 个样本上的估计值

**Linear Regression: Analytical Solution**

<img src="./pic/image-20251226192521548.png" alt="image-20251226192521548" style="zoom:33%;" />

* 训练误差的矩阵形式
* 向量范数的定义，二次型
* 最小化：二次型为 $w$ 的函数，对 $w$ 求导，令导数为0

<img src="pic/image-20250922165008356.png" alt="image-20250922165008356" style="zoom:67%;" />

* 求解：立方复杂度 $O(d^2(d+n))$，希望实际中有线性复杂度的方法

<img src="./pic/image-20251226192753392.png" alt="image-20251226192753392" style="zoom:33%;" />

#### 2.1.1 ==Optimization==

* 希望假设函数：连续，光滑，可导

**Gradient**

<img src="pic/image-20250922165221118.png" alt="image-20250922165221118" style="zoom:67%;" />

* 梯度定义：$\mathcal{L}$ 目标函数，$w$ 是 $d$ 维向量；每一维度求偏导 $g_i$ ，得到向量 $g$

<img src="pic/image-20250922165400345.png" alt="image-20250922165400345" style="zoom:67%;" />

* 梯度下降：$w - \eta g$
  * 沿着梯度的方向下降，函数会变小

* 一次泰勒展开 ，梯度下降只考虑了函数的一阶近似，一阶方法

**Gradient Descent (GD)** 梯度下降

<img src="pic/image-20250922165656023.png" alt="image-20250922165656023" style="zoom:67%;" />

* 随机初始化 $w$
  
* 超参数：学习步长，学习率 $\eta$
  * 学习率一般设置为先大后小

* 收敛速度，收敛速率：对于凸函数来说，理论收敛速率为 $O(1 / \sqrt{T})$ ，经过 $T$ 次迭代，误差变为 $1 / \sqrt{T}$

* 复杂度 $O(dnT)$ 

**Stochastic Gradient Descent (SGD)**

* 随机选择 $m$ 条样本，计算目标函数对参数 $w$ 的梯度
  * 每一轮计算速度快

* 复杂度 $O(dmT)$ ，受大数据的规模的影响较小
* 二次型，鞍点处的梯度为0，在梯度下降时无法逃出，使用随机梯度下降可以逃离鞍点
  * 如果鞍点十分平滑，可能 SGD 也无法逃出


<img src="./pic/image-20251226194045819.png" alt="image-20251226194045819" style="zoom:33%;" />

#### 2.1.2 Statistical View: Maximum Likelihood Estimation

为什么使用平方误差损失函数？

**Likelihood in Parametric Models**

<img src="pic/image-20250929153300463.png" alt="image-20250929153300463" style="zoom:67%;" />

* 参数化模型
* 生成式人工智能：参数 $\theta$ 已知，从中采样

<img src="pic/image-20250929153358339.png" alt="image-20250929153358339" style="zoom:67%;" />

* 似然函数（接近0，数值不稳定），对数似然函数（数值稳定）

**Maximum Likelihood Estimation (MLE)** 最大似然函数

<img src="pic/image-20250929153515134.png" alt="image-20250929153515134" style="zoom:67%;" />

* 做分布假设，将似然函数转换为 $\theta$ 的函数
* 损失函数与分布假设一一对应

**Linear Regression: Statistical View**

<img src="pic/image-20250929153858422.png" alt="image-20250929153858422" style="zoom:67%;" />

* $p(x) = \Sigma_y p(x,y) = \Sigma_y p(x ~|~ y) ~ p(y)$ 
  * $p(x)$ 较复杂

* 判别式模型 discriminative model：不建模 $p(x)$ ，使用经验分布，假设 $p(x) = \frac{1}{n}$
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
  * 通过这些假设，将最大似然估计约简为线性回归

<img src="pic/image-20250929160241233.png" alt="image-20250929160241233" style="zoom:67%;" />

### 2.2 ==Nonlinearization==

>  AI 中建模非线性的两种方法：基函数、局部加权

**Basis Function** 基函数

<img src="pic/image-20250929155513721.png" alt="image-20250929155513721" style="zoom:67%;" />

* 特征映射 Feature map，将 $x$ 的特征空间（原始特征空间） 映射到 新的 $z$ 的特征空间（新的特征空间）
* 镜像基函数 Radial basis functions (RBF)
  * 基于高斯分布构造的，d个高斯分布构成了一个坐标系
  * 衡量该点，落在哪个高斯分布中
* 对于 $x$ 的坐标系变换

<img src="pic/image-20250929155716394.png" alt="image-20250929155716394" style="zoom:67%;" />

* 仍然是线性模型
  * 因为对于参数 $w$ 来说是线性的
  * 对于输入 $x$ 是非线性的，但是 $x$ 是已知的，$\phi$ 也是已知的，不影响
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
* C：错误
  * SGD比GD单步更快
  * 不需要更多迭代。SGD更容易跳出局部极值，迭代次数取决于原本的问题是什么：问题是凸的，GD更快；问题不是凸的，SGD更快
  * SGD收敛时间较短
* D：正确

### 2.3 ==Regularization==

正则化，规范化

#### 2.3.1 ==L1 and L2 Norm==

<img src="./pic/image-20251226205830246.png" alt="image-20251226205830246" style="zoom:33%;" />

* 假设空间过大时，会发生过拟合（==训练误差小，测试误差大==）
* 过拟合的原因：训练样本不够，在很大的空间中，某些区域没有样本
* 怎么避免过拟合？1. 增加数据；2. 减少基函数（特征个数，超参数选择问题）
* 多项式函数过拟合原因：多项式函数是全局函数
* 希望：系数较小，范数较小，引入范数

**Linear Regression: L2-Regularization**

<img src="pic/image-20250929161921187.png" alt="image-20250929161921187" style="zoom:67%;" />

* $||w||$ 在几何上的意义，是一个球。$\lambda$ 越大，球的半径越小（拉格朗日乘子法）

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

* 菱形，是零范数（非凸）的凸包 -> 一范数
* 半径变小，正则化强度变强，假设空间变小，更不容易过拟合，可能欠拟合

<img src="pic/image-20250929163226248.png" alt="image-20250929163226248" style="zoom:67%;" />

* 特征选择：在正则化的过程中，有一些特征非零，有些特征归零了
* 一范数正则化具有特征选择的能力，选出重要的特征，稀疏解。对应深度学习中，神经元的裁剪
* 二范数正则化不具有特征选择的能力，可以进行权重衰减 weight decay

**Convex Function** 凸函数

<img src="./pic/image-20251226211102708.png" alt="image-20251226211102708" style="zoom:33%;" />

**Subgradient** 次梯度

* 凸性和函数是否可导没有必然联系
* 有些函数，在一些点没有梯度，但是函数本身是凸的

<img src="pic/image-20250929163830537.png" alt="image-20250929163830537" style="zoom:67%;" />

* 次梯度：线在函数图像下方即可，不需要函数在该点可以求导
* 次梯度下降：沿着在一点，在函数图像下方的线（次梯度）
* 次梯度下降的数学性质与梯度下降是一样的
* 可以使用次梯度下降，求解一范数正则化线性回归

**Subgradient Descent**

<img src="pic/image-20250929164203827.png" alt="image-20250929164203827" style="zoom:67%;" />

#### 2.3.2 Statistical View: Maximum a Posteriori Estimation

正则化的统计含义

<img src="pic/image-20250929164424737.png" alt="image-20250929164424737" style="zoom:67%;" />

* 贝叶斯法则
* 后验 = 似然 * 先验
  * 数据集 $D$ 较小时，先验更强；数据集较大时，先验较弱

**Maximum A Posteriori Estimation (MAP)** 最大后验估计

<img src="pic/image-20250929164724866.png" alt="image-20250929164724866" style="zoom:67%;" />

* 最大后验估计，包含了最大似然估计与最大先验
* 高斯噪声假设
  
  <img src="./pic/image-20251226211718499.png" alt="image-20251226211718499" style="zoom:33%;" />
  
  * 初始时，先验意义下认为 $w=0$ 概率最大，所有的特征都没有用
  * 协方差矩阵是对角阵，不同方向上的特征是一样重要的

<img src="pic/image-20250929165153778.png" alt="image-20250929165153778" style="zoom:67%;" />

* 对于输入的特征 $x$ ，引入基函数，转换到新的特征空间
* 高斯噪声，平方误差损失函数
* 高斯先验 -> 二范数正则化；拉普拉斯先验 -> 一范数正则化
* 最重要的问题：假设函数是什么？

<img src="pic/image-20250929165515846.png" alt="image-20250929165515846" style="zoom:67%;" />

* A：正确。一范数正则化更容易获得稀疏解。稀疏解可以用于神经网络的剪枝
* B：错误。可以降低测试误差，避免过拟合。但是加入正则化，不能降低训练误差，正则化较强时，假设空间较小，很难找到一个假设，在训练集上训练误差较小。
* C：正确。线性回归模型等价于高斯噪声假设下线性模型的最大似然估计。
* D：正确。从广义上看，正则化泛指那些可以简化假设空间复杂度的方法。

### 2.4 ==Linear Classification==

线性分类

#### 2.4.1 ==Logistic Regression==

>  逻辑斯特回归

**Regression to Classification**

<img src="pic/image-20251013152713621.png" alt="image-20251013152713621" style="zoom:67%;" />

* 平方误差损失函数
* 阶跃函数 -> 激活函数的思想

<img src="pic/image-20251013152829152.png" alt="image-20251013152829152" style="zoom:67%;" />

* 0/1损失函数，对于分类问题来说更合理，相当于在计算错误率
* 平方误差损失函数容易对误差产生过高的估计，过于强调某几个错误
* 针对 y=1 这一类的图像

**Logistic Regression: Sigmoid Function**

<img src="pic/image-20251013153253611.png" alt="image-20251013153253611" style="zoom:67%;" />

* 阶跃函数的问题：在0处不可导、导数几乎处处为0，梯度下降、随机梯度下降不可用
* Sigmoid Function：阶跃函数的连续的、可导的、松弛的版本
* 用 $\sigma(h(x))$ 来逼近 $p(y=1|x)$ ，参数化方法
  * 其中 $h(x)$ 为 $x$ 的线性函数，参数为 $w$
  * 加上 $\sigma$ 激活（假设空间变了）
  * 概率中的参数化方法，参数化模型：引入一组带有参数的模型，用参数化模型的结果来代替概率
  * 这种代替是否会产生误差？ 
    * $p(y=1|x)$ 这个概率在现实中客观存在，但难以计算
    * 用参数化表示，会有逼近误差（客观存在）

**Logistic Regression: Loss Function**

* 平方损失函数不好，非凸，不满足单调性

**Logistic Regression: Statistical View**

<img src="pic/image-20251013154719799.png" alt="image-20251013154719799" style="zoom:67%;" />

* 分布假设：离散变量的伯努利分布假设
* 最大似然估计 MLE
  * $n$ 条样本
  * 蓝色框中的式子，等价于一个 if case；实际中 $y_i$ 只会有一种选择；参数化模型对于每一条样本 $(x_i, y_i)$ 发生的概率
* 参数化建模的重要思想，对于海量的样本，抽取出了一个共性 $w$

**Logistic Regression: Cross-Entropy Loss**

交叉熵损失函数（负对数似然函数，对数似然函数）

<img src="pic/image-20251013155522373.png" alt="image-20251013155522373" style="zoom:67%;" />

* 上下两个式子，是对偶的
* 交叉熵损失函数的统计含义：离散变量随机实验，最大似然估计时，最优的参数模型对应的目标函数
  * 分类问题，统计意义上最优的损失函数

**Logistic Regression: Regularization**

<img src="pic/image-20251013160150385.png" alt="image-20251013160150385" style="zoom:67%;" />

* 线性可分
* 线性不可分
  * 非线性可分
  * 非线性不可分，实际中最常见，且最难

<img src="pic/image-20251013160222931.png" alt="image-20251013160222931" style="zoom:67%;" />

* 凸函数可能有很多解（弱凸），对应的目标函数值都是最小值。引入正则化（二次函数强凸，只有一个全局最优值），解决罗吉斯特回归的多解问题

<img src="pic/image-20251013160610097.png" alt="image-20251013160610097" style="zoom:67%;" />

#### 2.4.2 ==Softmax Regression==

**Multiclass Classification** 多分类问题

<img src="pic/image-20251013160643242.png" alt="image-20251013160643242" style="zoom:67%;" />

* C-分类
* 贝叶斯决策准则：取最大值，取概率最大的那一类，从概率意义上误差最小

**Softmax Regression: Softmax Function**

<img src="pic/image-20251013160816570.png" alt="image-20251013160816570" style="zoom:67%;" />

* Softmax Regression 多类逻辑回归
* 引入激活函数：softmax function（max函数的soft版本）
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

* 缺点1：过度确信
* 缺点2：多解问题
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

* 对超平面的需求
  1. 超平面能将所有数据点分类正确
  2. 在这样的超平面中，找到间隔最大的
* 绿色：间隔，$w, b$ 的函数
* 蓝色不等式：符号相同，且有1的余量（某个常数）

**Recall: Point-Hyperplane Distance** 点到平面的距离公式

<img src="pic/image-20251013164446733.png" alt="image-20251013164446733" style="zoom:67%;" />

**Hard-Margin Support Vector Machine**

<img src="pic/image-20251013164519917.png" alt="image-20251013164519917" style="zoom:67%;" />

* 在所有样本都分类正确（加了裕度1）的情况下，让间隔尽量大

<img src="pic/image-20251013164713476.png" alt="image-20251013164713476" style="zoom:67%;" />

* 线性约束二次优化问题

**总结：硬间隔支持向量机**

<img src="./pic/image-20251226222409045.png" alt="image-20251226222409045" style="zoom:33%;" />

* 该推导的前提条件：需要数据是线性可分的
* 在实际应用中，该模型还不够用 -> 引出软间隔支持向量机

**Soft-Margin Support Vector Machine** 软间隔支持向量机

<img src="pic/image-20251013164923074.png" alt="image-20251013164923074" style="zoom:67%;" />

* 允许一些点是错误的
* 引入松弛变量 $\xi_i$ （式子中红色、紫色部分），允许样本 < 1
  * 衡量过错的程度，要求过错要足够小


<img src="pic/image-20251013165259312.png" alt="image-20251013165259312" style="zoom:67%;" />

* 拉格朗日乘子法，引入拉格朗日乘子 $C$ ，将粉色的约束项放进目标函数中，更好处理
  * 带约束优化问题 -> 不带约束优化问题

* 上下两个问题在数学上是等价的，但是需要配置的超参数不同（$n'$ , $C$），$n'$ 更好配（因为有统计含义），但是下面的不带约束优化问题的优化过程更简单

<img src="pic/image-20251013165735695.png" alt="image-20251013165735695" style="zoom:67%;" />

* 最大间隔：绿色的一项
* 松弛变量：紫色的部分，希望放水的总量尽量小
* 蓝色：希望 n 条训练样本尽量都做对，有一定防水
* 还有 $2n$ 个约束
  * 方法一：将这 $2n$ 个约束写到目标函数上
  * 方法二：用带约束的优化问题来求解

* 线性约束，二次优化问题

### 3.2 Optimization

#### 3.2.1 Constrained Optimization

约束优化问题，带约束的优化问题

**Convex Optimization**  凸优化

<img src="./pic/image-20251226224147214.png" alt="image-20251226224147214" style="zoom:33%;" />

**Equality Constraints**  等式约束

<img src="pic/image-20251020153807178.png" alt="image-20251020153807178" style="zoom: 33%;" />

* constraint surface 约束曲面（红色曲面），约束在高维空间中是一个曲面
* $g(x)$ 在该曲面上的导数 $\nabla_x g(x)$，垂直于切面（对于所有 $x$）
* $f(x)$ 在 $x^*$ 处的导数 $\nabla_x f(x)$，也垂直于切面（$f(x^*)$ 是最小值）
* 导函数是平行向量，平行向量条件： $\nabla_x f(x)$ 和  $\nabla_x g(x)$ 平行

**Lagrangian Function**

<img src="pic/image-20251020154134202.png" alt="image-20251020154134202" style="zoom:33%;" />

* 对拉格朗日函数求导，包括对自变量 $x$ 求导和对拉格朗日乘子 $\mu$ 求导
  * 对 $x$ 求导，能够表示 $f$ 和 $g$ 的导数为0
  * 对 $\mu$ 求导，能够表示原问题的约束 $g(x)=0$

* 拉格朗日函数的驻点，会得到原问题的一个解
* 将带约束优化问题，转换为了不带约束的优化问题（拉格朗日函数本身没有约束）

**Inequality Constraints**  不等式约束

<img src="pic/image-20251020154353724.png" alt="image-20251020154353724" style="zoom:33%;" />

* 约束中依然包含了 $g(x)=0$ ，依然要求导数平行
* 如果最优解在里面，即 $g(x)<0$ ，$x_B$ 为最小值的情况 
  * 相当于不带约束优化问题
  * 相当于约束不起作用了，直接另 $\lambda=0$ ，求解拉格朗日函数

* 如果最优解在边界上，即 $g(x)=0$ ，$x_A$ 为最小值的情况
  * 两个导数互相平行，且方向相反
    * $g(x)$ 在该曲面上的导数 $\nabla_x g(x)$，垂直于切面向外
    * $f(x)$ 在该点处的导数 $\nabla_x f(x)$，垂直于切面向内
      * 不等式约束定义了区域内与区域外，有区域内与区域外的概念
      * 区域中找不到一个点 $x_B$ 比 $x_A$ 更小了
  * 对两个函数的导数的方向有要求，表达为要求 $\lambda > 0$

**Karush-Kuhn-Tucker Conditions (KKT)**

<img src="pic/image-20251020154834233.png" alt="image-20251020154834233" style="zoom:33%;" />

* KKT条件：原始条件 + 对偶约束 + 补充条件；用来表示不等式约束时，拉格朗日函数的条件
* 约束条件变多了？

**General Lagrangian Function**

* 从一个约束，推广到多个约束

  <img src="pic/image-20251020155132900.png" alt="image-20251020155132900" style="zoom:33%;" />

  * 原始问题：$J+K$ 个约束

* 算法

  <img src="pic/image-20251020155316260.png" alt="image-20251020155316260" style="zoom: 33%;" />

  * 拉格朗日方法的线性可扩展性：从一个约束，推广到多个约束
  * 约束转换为了 $j$ 个简单约束
  * 满足 KKT 条件的解 $x^*, \lambda^*, \mu^*$ ，是带约束优化问题的最优解

**Primal Problem and Dual Problem**  原始问题与对偶问题

* 对偶问题：原始问题更简单的形式，它们的解是等价的

<img src="pic/image-20251020155914659.png" alt="image-20251020155914659" style="zoom:33%;" />

* 最小化原始目标等价于求解原始问题

* 详细讲解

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

* 极小极大定理：瘦死的骆驼比马大；一个最大值的最小值 $\ge$ 一个最小值的最大值

* 且仅当是凸优化问题时，求解原始问题等价于求解对偶问题

* 对偶性，弱对偶性：对偶函数的最大值 $\max_{\substack{\lambda \in \mathbb{R}^J \\ \mu \in \mathbb{R}^K}} \Gamma(\lambda, \mu)$ $\leq$ 原始问题的最小值 $\min_{x \in \mathbb{R}^d} \Pi(x)$

* 什么时候等号成立？

  * 原问题是凸优化问题时，等号成立，可以将原问题转换为对偶问题

  * 原问题非凸时，严格 <

* 详细讲解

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

**Soft-SVM: Dual Problem** 对偶问题

<img src="pic/image-20251020164308406.png" alt="image-20251020164308406" style="zoom:33%;" />

* 绿色（最大间隔），粉色（总放水量不能过大），蓝色（约束项）

<img src="pic/image-20251020164419639.png" alt="image-20251020164419639" style="zoom:33%;" />

* 将这几个等式带入（没有消掉的约束，都带入），写到目标函数中，得到

<img src="pic/image-20251020164614313.png" alt="image-20251020164614313" style="zoom:33%;" />

* 关于自变量 $\alpha$ ，目标是关于 $\alpha$ 的二次函数，约束是关于 $\alpha$ 的线性函数（bounding box约束、等式约束），计算方便
* SMO方法，更高效的针对专门问题的定制算法
* 找不到一个求解 $b$ 的方程，需要利用 $w$ 和 $b$ 的关系

<img src="pic/image-20251020165337845.png" alt="image-20251020165337845" style="zoom:33%;" />

* $\alpha_i = 0$ 的样本，对决策面没有影响，对于夹板之外的点
* 决策面由 $\alpha_i \neq 0$ 的样本决定（支持向量）
  * $0 < \alpha_i < C$ ，对应夹板上的点
  * $\alpha_i = C$ ，对应夹板里的点

* 支持向量，$\alpha_i \neq 0$ 的样本较少，有稀疏解，推理速度快

<img src="pic/image-20251020165733800.png" alt="image-20251020165733800" style="zoom:33%;" />

* 支持向量机的求解，比线性模型复杂，能否用简单的方法求解？

<img src="pic/image-20251020165818053.png" alt="image-20251020165818053" style="zoom: 67%;" />

* A：错误。$C=0$ ，说明不加约束，放水变量可以任意大，支持向量机的一种退化形式
* B：正确。0，在超平面上
* C：正确。
* D：正确。$\xi_i$ 越大，放水更多，置信度更低。$\xi_i$ 本质上是置信度

#### 3.2.3 ==Primal Problem: Stochastic Gradient Descent==

**Soft-SVM: Primal Problem**  原始问题

<img src="pic/image-20251020182832731.png" alt="image-20251020182832731" style="zoom:33%;" />

* $2n$ 个不等式约束，写成矩阵形式

* 二次优化问题，理论上可以调软件包来做，但是复杂度正比于 $(d+N+1)^2$ ；大数据 or 参数量较大时，难以接收


<img src="./pic/image-20251227001152100.png" alt="image-20251227001152100" style="zoom:33%;" />

* 如果不带约束，就可以调用随机梯度下降 SGD
  * 优势：逃离鞍点、快、好实现

<img src="pic/image-20251020183343513.png" alt="image-20251020183343513" style="zoom:33%;" />

* 想要使用 SGD，需要将带约束优化问题转换为不带约束优化问题
  * 约束优化问题：这里是二次优化问题，线性约束，自变量是 $w, b, \xi_i$ ，关于 $w$ 的二次问题，关于 $b, \xi_i$ 的一次问题


<img src="./pic/image-20251227001612177.png" alt="image-20251227001612177" style="zoom:33%;" />

* 消掉 $\xi_i$ ， $\xi_i$ 的最优解是 $\text{max} \{0, 1 - y_i(w \cdot x_i + b)\}$ ，转换为不带约束的优化问题
* 合页损失函数 Hinge loss $l(f(x),y) = \max\{0, 1-yf(x)\}$

<img src="pic/image-20251020183754524.png" alt="image-20251020183754524" style="zoom:33%;" />

* 最小化 01 损失函数的上界，替代法，替代的损失函数具有更好的数学性质

<img src="pic/image-20251020184110687.png" alt="image-20251020184110687" style="zoom:33%;" />

* 最终输出：最后的 $w^T$，或者 $w$ 的平均值（滑动平均）
* 现在的支持向量机是一个强凸函数，因为有二范数正则化，强凸问题更好优化
* 优化和泛化的孪生视角

<img src="pic/image-20251020193625816.png" alt="image-20251020193625816" style="zoom:33%;" />

* 不带约束的优化问题，可以使用梯度下降等方法
* 仍然是线性问题，如何处理非线性问题？基函数

### 3.3 Kernel Method

> 在 SVM 的对偶问题（Dual Problem）中，我们要用的其实不是数据点 $x$ 本身，而是它们的内积 $(x_i \cdot x_j)$ 
>
> 定义：核函数 (Kernel Function) $k(x_1, x_2)$ 是一个能够直接在低维空间计算，但结果等同于高维空间内积的函数
> $$
> k(x_1, x_2) = \Phi(x_1) \cdot \Phi(x_2)
> $$
> 优势：1. 隐式计算：不需要知道 $\Phi(x)$ 长什么样；2. 计算高效：计算 $k(x_1, x_2)$ 的复杂度通常只跟原始维度 $d$ 有关（$O(d)$），而跟高维维度 $\tilde{d}$ 无关

**Basis Function**

* 使用基函数，将特征空间映射到新的特征空间
* 将线性模型作用在新的特征空间上
* 基函数的优点：可解释性
* 基函数的缺点：基函数太多了，特征容易爆炸（维度爆炸）

**Kernel Function** 核函数

<img src="pic/image-20251027153343133.png" alt="image-20251027153343133" style="zoom: 33%;" />

* 几何含义：任意两个特征 $x_1$，$x_2$，将这两个特征通过基函数，映射到新的空间中，算内积，得到距离（相似度）
  * 核函数与基函数的关系：核函数是基函数映射到高维空间后结果的内积
  * 基函数：显式；核函数：隐式
* 核函数是一种用于计算两个向量在某个（可能非常高维甚至无限维的）特征空间中内积的函数
* 核函数 $k(x_1, x_2)$ 的巧妙之处在于，它允许我们直接计算出 $\Phi(x_1) \cdot \Phi(x_2)$ 的值，而完全不需要知道（或计算）高维特征向量 $\Phi(x_1)$ 和 $\Phi(x_2)$ 的具体形式。这种方法被称为“核技巧”（Kernel Trick）
  * 只需要计算相似度，不需要考虑两个点原来的向量 -> 注意力技术

* 使用核函数，不需要对数据做向量化了

**Polynomial Kernel**

<img src="pic/image-20251027153818043.png" alt="image-20251027153818043" style="zoom:33%;" />

* 多项式基函数与多项式核函数一一对应
* 二次特征：特征交叉，算任意两个特征（如 $x_i, x_j$）之间的相似度，应用于推荐系统
  * 缺点：复杂度较高，二次

<img src="pic/image-20251027153938362.png" alt="image-20251027153938362" style="zoom:33%;" />

<img src="pic/image-20251027154050354.png" alt="image-20251027154050354" style="zoom:33%;" />

* 而核函数的计算复杂度，仍然是线性的

**Radial Basis Function Kernel (RBF)**  镜像基函数核函数

<img src="pic/image-20251027154351750.png" alt="image-20251027154351750" style="zoom:33%;" />

* 也叫高斯核函数，$k(x_1, x_2) = \exp\left(-\frac{\|x_1 - x_2\|^2}{2\sigma^2}\right)$ 
* 无穷次多项式对应的基函数取完内积后的形式
  * RBF 核对应的特征空间维度是 无穷大 (Infinite-dimensional) 的
  * 这意味着 RBF 核拥有无限的表达能力，理论上可以拟合任意复杂的边界

* 超参数 $\sigma$ ：标准差，带宽参数
  * 技巧：统计思想，取样本中的中位数

**Kernel Functions on Vector Data**

<img src="pic/image-20251027155133742.png" alt="image-20251027155133742" style="zoom:33%;" />

* 常见的核函数：线性核、多项式核、高斯核
  * 多项式核 $k(x_1, x_2) = (x_1 \cdot x_2 + c)^d$，等价于包含所有直至 $d$ 阶的多项式特征的映射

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
  * 如果函数 $k(\cdot, \cdot)$ 在空间 $\mathcal{X} \times \mathcal{X}$ 上是对称的 (symmetric)，那么它是一个有效的核函数（即存在某个特征空间及其映射 $\Phi$），**当且仅当**对于任意有限的输入数据集 $\{x_1, x_2, ..., x_m\}$，其对应的核矩阵 (Kernel Matrix) 是半正定的 (Positive Semi-Definite, PSD) 

* 多个核函数的线性组合（要求：权重大于等于零），都是核函数
* $K$ 是对称阵，特征值都是实数，特征值越大的对应的基函数越重要
* 对核函数进行分解：特征向量 -> 基函数；特征值 -> 基函数的重要性

#### 3.3.1 Kernel SVM

> 核方法的应用：Kernel SVM
>
> 有了核函数，我们只需要把 SVM 对偶问题中的内积 $x_i \cdot x_j$ 替换为 $k(x_i, x_j)$，就得到了 Kernel SVM

<img src="pic/image-20251027160547105.png" alt="image-20251027160547105" style="zoom:33%;" />

<img src="pic/image-20251027160559852.png" alt="image-20251027160559852" style="zoom:33%;" />

* 对偶形式，推理时，只依赖于核函数
* 训练SVM，不一定需要知道数据的特征向量，只要数据之间的核函数就行

**Kernel SVM vs.Weighted KNN**

<img src="pic/image-20251027160953542.png" alt="image-20251027160953542" style="zoom:33%;" />

* Kernel SVM 其实就是一种加权的 K-近邻 (Weighted KNN)，它根据测试点 $x$ 与支持向量 $x_i$ 的相似度（由 Kernel 衡量）来进行加权投票

* SVM：半参数化方法（学习了参数 $\alpha$，又保留了样本）

* K近邻：非参数化方法（在推理时，依然依赖样本）

<img src="./pic/image-20251227105116394.png" alt="image-20251227105116394" style="zoom:33%;" />

<img src="pic/image-20251027161335673.png" alt="image-20251027161335673" style="zoom:50%;" />

A. Soft-SVM对偶形式中的拉格朗日乘子 $\alpha_i \neq 0$ 时，对应的数据点 $(x_i, y_i)$ 为支持向量

- 这是正确的
- 在Soft-SVM的KKT条件中，$\alpha_i \neq 0$ 的数据点被称为支持向量（Support Vectors, SVs）。这些点是对最终决策边界起决定性作用的关键样本，它们通常是那些在间隔边界上或在间隔内部（被错误分类或在软间隔容忍范围内）的点。

B. Soft-SVM对偶问题的最优解仅与支持向量有关

- 这是正确的
- Soft-SVM对偶问题的解是 $\alpha = (\alpha_1, ..., \alpha_n)$。通过这个解，我们可以计算出原始问题的解 $w$ 。$w$ 的计算公式为 $w = \sum_{i=1}^n \alpha_i y_i x_i$ 。由于非支持向量对应的 $\alpha_i = 0$，这个求和实际上只在 $\alpha_i \neq 0$（即支持向量）的索引上进行。因此，最优的决策边界（由 $w$ 和 $b$ 决定）仅仅由支持向量所决定。

C. 引入核函数的目的在于将数据映射到新的特征空间，使得数据更易线性可分

- 这是正确的
- 现实中很多数据在原始输入空间（Input Space）中并不是线性可分的。核方法（Kernel Method）通过一个**基函数 $\Phi$** 将数据从原始空间 $\mathcal{X}$ 映射到一个高维（甚至无限维）的特征空间 $\mathcal{Z}$。其目的就是期望数据在新的特征空间 $\mathcal{Z}$ 中变得线性可分（或更容易线性可分），这样就可以在高维空间中使用线性分类器（如SVM）来解决原始空间中的非线性问题。

D. 两个核函数的任意线性组合 $\gamma_1 k_1 + \gamma_2 k_2$ 仍是核函数

- 这是错误的
- 根据**Mercer定理**，一个函数 $k$ 能作为核函数，其对应的核矩阵 $K$ 必须是半正定的（$K \ge 0$） 
- 如果 $k_1$ 和 $k_2$ 是核函数，它们对应的核矩阵 $K_1$ 和 $K_2$ 都是半正定的。要使它们的线性组合 $\gamma_1 K_1 + \gamma_2 K_2$ 仍然是半正定的，必须要求系数 $\gamma_1$ 和 $\gamma_2$ 是**非负**的（即 $\gamma_1, \gamma_2 \ge 0$）
- 题目中的“任意线性组合”意味着 $\gamma_1, \gamma_2$ 可以取负数。如果 $\gamma_1, \gamma_2$ 为负数，则不能保证 $\gamma_1 K_1 + \gamma_2 K_2$ 仍然是半正定的。因此，这个说法是错误的。

#### 3.3.2 Representer Theorem（不要求）



## 4 Learning Theory

> 核心目标：探讨什么样的任务是可以被有效学习的，以及是否存在学习保证
>
> * 我们如何保证在训练集上表现良好的模型（经验误差小），在未见过的测试集上也能表现良好（期望误差小）？ 即推导泛化界 (Generalization Bound)。

### 4.1 ==Probably Approximately Correct (PAC)==

> 概率近似正确  PAC (Probably Approximately Correct): 这是一个概率框架。我们希望算法以极高的概率（$1-\delta$, Probably），学到一个误差极小（$\epsilon$, Approximately Correct）的模型
>
> 误差分解: 泛化误差通常被分解为 **偏差 (Bias)** 和 **方差 (Variance)**，或者 **近似误差 (Approximation Error)** 和 **估计误差 (Estimation Error)** 。我们主要关注如何控制估计误差

**Machine Learning: Statistical View**

<img src="pic/image-20251027162308826.png" alt="image-20251027162308826" style="zoom:33%;" />

* 统计视角：随机变量 + 概率分布；假设真实世界中，存在一个真实的分布 $D$ 
* 独立同分布假设 IID：训练集和测试集的数据都是独立同分布（Independent and Identically Distributed）地从同一个潜在分布 $D$ 中采样的
* 有限样本假设：$n$ 条样本，作为数据集

**IID and OOD**

<img src="pic/image-20251027162515424.png" alt="image-20251027162515424" style="zoom:33%;" />

* OOD：out-of-distribution
* 未来样本与训练样本的关系：独立同分布IID or 非独立同分布OOD？

* 大模型研究：是否能泛化到 OOD 数据上？目前没有特别严格的理论保证

**Generalization**  泛化

* Learning $\neq$ Fitting
* 学习不仅仅是拟合，希望有泛化能力 Generalization
  * 学习：具有泛化能力的拟合


<img src="pic/image-20251027163143704.png" alt="image-20251027163143704" style="zoom:33%;" />

> 本讲目标：推导出该曲线背后的数学公式

**Expected Error vs. Empirical Error**

* **期望误差 Expected Error** $\mathcal{E}(h)$

  <img src="pic/image-20251027163545088.png" alt="image-20251027163545088" style="zoom:33%;" />

  * 定义：模型 $h$ 在**整个数据分布 $D$** 上的平均误差

    * 定义在分布 $D$ 上

  * 数学表达：它是损失函数 $l(h(x), y)$ 在联合分布 $D(x, y)$ 上的数学期望
    $$
    \mathcal{E}(h) = \mathbb{E}_{(x,y) \sim D} [l(h(x), y)]
    $$
  * 特点

    * 泛化：期望误差 $\mathcal{E}(h)$ 小
      * 期望误差 $\mathcal{E}(h)$ 是模型在未见过的测试数据上的真实表现，是我们最终真正想要最小化的目标
    * 不可知性：分布 $D$ 未知，期望误差 $\mathcal{E}(h)$ 有定义，但无法计算

* **经验误差 Empirical Error** $\hat{\mathcal{E}}_{\mathcal{D}_n}(h)$

  <img src="./pic/image-20251123111724322.png" alt="image-20251123111724322" style="zoom: 50%;" />

  * 定义：模型 $h$ 在**训练数据集 $\mathcal{D}_n$** 上的平均误差

    * 随机变量的实例化过程，定义在数据集 $D_n$ 上
  * 数学表达：它是 $n$ 个训练样本上的平均损失
    $$
    \hat{\mathcal{E}}_{\mathcal{D}_n}(h) = \frac{1}{n} \sum_{i=1}^n l(h(x_i), y_i)
    $$
  * 特点

    * 完全可知的，可以计算
    * 是期望误差的无偏估计
* 期望误差与经验误差的关系

  * 只有经验误差 $\hat{\mathcal{E}}_{\mathcal{D}_n}(h)$ 是可以计算的，期望误差 $\mathcal{E}(h)$ 是无法计算的
  * 训练误差、验证误差、测试误差
    * 都是经验误差，都是在数据集上计算的
    * 其中，测试误差是为了观察、逼近期望误差

  * 经验误差的期望是期望误差，经验误差是期望误差的无偏估计

* **贝叶斯误差 Bayes error**

  <img src="./pic/image-20251123111751020.png" alt="image-20251123111751020" style="zoom:50%;" />

  * 基于期望误差定义的
  * 可测度的函数 $h$ 中，找到一个函数，使得期望误差最小 -> 最小误差（贝叶斯误差）
    * 在所有可能的（可测量的）假设（hypothesis）$h$ 中，所能达到的最小期望误差
  * 贝叶斯误差，可以由贝叶斯决策公式得到，选择条件概率最大的（最优贝叶斯决策）
  * 在学习理论中，贝叶斯误差代表了给定数据分布的固有噪声或模糊性所导致的不可约减的误差（Irreducible error）

**Bias-Variance Decomposition**

* 偏差-方差分解

<img src="pic/image-20251027164919406.png" alt="image-20251027164919406" style="zoom: 50%;" />

* 使用**平方误差**作为损失函数的**回归问题**中（不一定是线性回归），期望误差 $\mathcal{E}(h)$ 可以写成：不确定性+偏差^2+方差
  $$
  \mathcal{E}_{L2}(x) = \text{Noise} + \text{Bias}^2 + \text{Variance}
  $$

  * 模型越复杂，偏差越小但方差越大，容易过拟合；模型越简单，偏差越大但方差越小，容易欠拟合
* 数据集 $D$ 也有随机性，不同的数据集训练出来的模型不一样，$h_D$ 是一个估计量、随机变量，可以对 $h_D$ 求方差、期望
* 三部分含义
  1. 噪声 (Noise) / 不可约误差 (Irreducible Error)：$Var(y|\boldsymbol{x}) = \mathbb{E}_y [ ( f^*(\boldsymbol{x}) - y )^2 \mid \boldsymbol{x} ]$
     - 也被称为贝叶斯误差 (Bayes Error) 
     - 这是数据本身的噪声，来源于数据分布内在的随机性（$y$ 的随机性）
     - 特点：这是误差的下界
       - 即使是完美的模型（贝叶斯最优分类器或回归函数 $f^*$）也无法消除这部分误差
  2. 偏差 (Bias) 的平方: $\text{Bias}[h_{\mathcal{D}}(\boldsymbol{x})|\boldsymbol{x}]^{2} = (\mathbb{E}_{\mathcal{D}}[h_{\mathcal{D}}(\boldsymbol{x})] - f^*(\boldsymbol{x}))^2$
     - 它度量的是：在所有可能的训练数据集上训练出的模型的“平均预测值”（$\mathbb{E}_{\mathcal{D}}[h_{\mathcal{D}}(x)]$）与“真实最优函数”（$f^{*}(x)$）之间的差距
     - 含义：偏差反映了模型的拟合能力
       - 高偏差通常意味着模型太简单，捕捉不到数据的真实规律，导致欠拟合 (Underfitting)
  3. 方差 (Variance): $Var_{\mathcal{D}}[h_{\mathcal{D}}(\boldsymbol{x})|\boldsymbol{x}] = \mathbb{E}_{\mathcal{D}}[(h_{\mathcal{D}}(\boldsymbol{x}) - \mathbb{E}_{\mathcal{D}}[h_{\mathcal{D}}(\boldsymbol{x})])^2 \mid \boldsymbol{x}]$
     - 定义：它衡量了模型预测值在不同训练集上的波动程度（离散程度）
       - 当训练数据集 $\mathcal{D}_n$ 发生变化时，模型的预测值 $h_{\mathcal{D}_n}(x)$ 自身的波动程度
       - 即模型对训练数据的敏感度
     - 含义：方差反映了模型的稳定性
       - 高方差意味着模型对训练数据非常敏感，换一组训练数据，预测结果就会大变
       - 高方差意味着模型过于复杂，过度拟合了训练数据中的随机噪声，导致过拟合 (Overfitting) 

<img src="pic/image-20251027164944365.png" alt="image-20251027164944365" style="zoom:33%;" />

* 偏差-方差权衡 (Bias-Variance Tradeoff)
  - **低复杂度**模型（如简单线性模型）：通常具有**高偏差**（拟合能力差）和**低方差**（模型稳定，不容易受特定数据影响），容易导致欠拟合
  - **高复杂度**模型（如高阶多项式或深度神经网络）：通常具有**低偏差**（拟合能力强，平均预测准）和**高方差**（模型不稳定，对数据扰动敏感），容易导致过拟合
  - 机器学习的目标就是在这两者之间找到一个“最佳拟合”（Best Fit），选择一个合适的模型复杂度，使得偏差的平方和方差之和最小，从而获得最低的（除贝叶斯误差外的）总泛化误差

**Approximation Error vs. Estimation Error**  估计误差、近似误差

<img src="pic/image-20251027165426756.png" alt="image-20251027165426756" style="zoom:33%;" />

* 图示符号意义
  * $f$ ：真实的目标函数 (Target function)
  * $\mathcal{H}$：假设空间 (Hypothesis Space)
  * $h^*$ ：最优假设 (Best hypothesis)
  * $h$ ：学到的假设 (Learned hypothesis)
* 先验知识：人为选择假设空间 $\mathcal{H}$ ，假设空间 $\mathcal{H}$ 给定后，逼近误差不变，只能减小估计误差
* 大数据：减小**估计误差 Estimation Error**，估计是一个统计过程
* 大模型：假设空间 $\mathcal{H}$ 扩大，减小**逼近误差/近似误差 Approximation Error**

**Generalization Bound **泛化界

* 估计误差 (Estimation Error)
  $$
  |\hat{\mathcal{E}}_{\mathcal{D}_n}(h) - \mathcal{E}(h)|
  $$

  * 即经验误差（训练集上的表现）与期望误差（真实表现）之间的差距

  * $h$ 给定时，期望误差没有随机性，是确定的；而经验误差有随机性，是随机变量 $\mathcal{D}_n$ 的函数

  * 故，估计误差是一个随机变量，以下式子表示一个随机事件，表示**近似正确**
    $$
    |\hat{\mathcal{E}}_{\mathcal{D}_n}(h) - \mathcal{E}(h)| \le \epsilon
    $$

* 近似正确是一个随机事件，可以定义这个随机事件的概率，希望近似正确这个随机事件是一个大概率事件，即希望以下概率不等式成立（概率近似正确）
  $$
  P(|\hat{\mathcal{E}}_{\mathcal{D}_n}(h) - \mathcal{E}(h)| \ge \epsilon) \le \delta \\
  \epsilon > 0, \epsilon \rightarrow 0 \quad \delta > 0, \delta \rightarrow 0
  $$

<img src="./pic/image-20251123113757738.png" alt="image-20251123113757738" style="zoom: 33%;" />

* 代表性高，好的样本 good samples，近似正确成立
* 代表性差，坏的样本 bad samples，估计误差大，近似正确不成立

**PAC Learning** 概率近似正确学习

> PAC 学习回答了：我们需要多少数据，才能以很高的概率学到一个误差很小的模型？

**中文定义**

<img src="./pic/image-20251124162323152.png" alt="image-20251124162323152" style="zoom: 50%;" />

<img src="./pic/image-20251124162348631.png" alt="image-20251124162348631" style="zoom:50%;" />

**英文定义**

<img src="./pic/image-20251123114338341.png" alt="image-20251123114338341" style="zoom:50%;" />

* 一个假设空间 $\mathcal{H}$ 被称为是 PAC 可学习的 (PAC-learnable)，必须满足以下条件
  1. 存在一个算法 $\mathcal{A}$：这个算法能从数据中学习
  2. **样本复杂度 (Sample Complexity)** 是多项式级别的
     - 所需的样本数量 $n$ 不能无限大
     - $n$ 必须是关于 $1/\epsilon$、$1/\delta$ 和假设空间大小 $|\mathcal{H}|$ 的多项式函数
       - 该多项式函数是一个下界、门槛
     - 直观理解：如果你要求精度提高一倍（$\epsilon$ 减半），或者信心提高一倍（$\delta$ 减半），所需的数据量不能呈指数级爆炸增长，只能是多项式增长（比如线性增长或平方增长）
* **$h_{\mathcal{D}_n}$**：算法利用 $n$ 个数据学出来的模型
* $h_{\mathcal{D}_n}$ 的期望误差 与 从假设空间 $\mathcal{H}$ 中期望误差最小的假设 $h^*$ 的期望误差 的差 -> Estimation error 估计误差
* 近似正确 + 概率正确
* 高效概率近似正确 efficient：算法 $\mathcal{A}$ 的时间复杂度和空间复杂度都是多项式的，使得PAC成立

<img src="./pic/image-20251123115523513.png" alt="image-20251123115523513" style="zoom: 33%;" />

* B 正确
* 不关心经验误差（学习中很容易找到一个经验误差小的假设）、不关心假设空间中最坏的假设

### 4.2 Probability Basics

> 为了证明即使有随机性，经验误差也不会偏离期望误差太远，引入一系列数学工具

**Basic Properties**

<img src="./pic/image-20251123120232978.png" alt="image-20251123120232978" style="zoom: 33%;" />

**Concentration Inequalities**  集中不等式

<img src="./pic/image-20251123121707667.png" alt="image-20251123121707667" style="zoom: 40%;" />

* 泛化界：期望误差的上界

<img src="./pic/image-20251123121732750.png" alt="image-20251123121732750" style="zoom:40%;" />

* 泛化界的研究，依赖于某一种形式的集中不等式

* 集中不等式：一类数学工具，用于描述随机变量是如何“集中”在其期望值附近的

* 一个简单的集中不等式：中心极限定理

* **Markov 不等式**

  * 假设：随机变量 $Z$ 是非负的

  $$
  P(Z \ge \epsilon) \le \frac{\mathbb{E}[Z]}{\epsilon}
  $$

  <img src="./pic/image-20251123121920972.png" alt="image-20251123121920972" style="zoom:33%;" />

  * 含义：随机变量不会超过期望太远

* **Chebyshev 不等式**
  
  <img src="./pic/image-20251227145616067.png" alt="image-20251227145616067" style="zoom:33%;" />
  
  * 单调增，非负 $\phi$

  $$
  P(|Z - \mathbb{E}[Z]| \ge \epsilon) \le \frac{Var(Z)}{\epsilon^2}
  $$
  <img src="./pic/image-20251123122239222.png" alt="image-20251123122239222" style="zoom:33%;" />
  
  * 含义：随机变量偏离期望的程度，上界受到方差的控制；方差控制随机变量的离散程度
  
* **大数定律 Weak Law of Large Numbers**

  <img src="./pic/image-20251123122350524.png" alt="image-20251123122350524" style="zoom:50%;" />

  * AI与大数据的不同：有限样本，不存在 $n \rightarrow \infin$

* **Chernoff Bound**  Chernoff 界

  * 对于任意随机变量 $V$ 和任意参数 $\lambda > 0$，有如下不等式成立
    $$
    P(V \ge \epsilon) \le \frac{\mathbb{E}[e^{\lambda V}]}{e^{\lambda \epsilon}}
    $$

  * 处理独立随机变量的和

    <img src="./pic/image-20251123123201648.png" alt="image-20251123123201648" style="zoom: 33%;" />

    <img src="./pic/image-20251123124052772.png" alt="image-20251123124052772" style="zoom:50%;" />

* **Hoeffding’s Lemma**  Hoeffding’s引理

  * 条件：设 $V$ 是一个有界随机变量，满足 $a \le V \le b$，且均值为 0（$\mathbb{E}[V]=0$）

  * 结论：对于任意 $\lambda > 0$，都有
    $$
    \mathbb{E}[e^{\lambda V}] \le e^{\frac{\lambda^2(b-a)^2}{8}}
    $$

  * 含义：指数函数的期望是有界的；有界随机变量的矩生成函数（Moment Generating Function）被一个二次函数指数所控制（类似于高斯分布的性质）

* **Hoeffding’s Inequality**  Hoeffding 不等式

  * 对于独立随机变量 $X_1, \dots, X_n$，若满足 $a_i \le X_i \le b_i$，则对于任意 $\epsilon > 0$
    $$
    P\left(\left|\sum_{i=1}^n (X_i - \mathbb{E}X_i)\right| \ge \epsilon\right) \le 2 \exp\left[-\frac{2\epsilon^2}{\sum_{i=1}^n (b_i - a_i)^2}\right]
    $$

    * 条件：随机变量有界

  * 对于独立变量 $Z_i \in [a, b]$，有：
    $$
    P\left(\left|\frac{1}{n}\sum_{i=1}^n Z_i - \mathbb{E}[Z]\right| \ge \epsilon\right) \le 2 \exp\left(-\frac{2n\epsilon^2}{(b-a)^2}\right)
    $$

  * 有限样本界：对所有 $n$ 都成立

* **McDiarmid’s Inequality**

  <img src="./pic/image-20251123124629729.png" alt="image-20251123124629729" style="zoom:40%;" />

  * 设定：设有 $n$ 个独立的随机变量 $X_1, X_2, \dots, X_n$，以及一个函数 $f: \mathcal{X}^n \to \mathbb{R}$

  * 稳定性条件：如果我们将函数 $f$ 的输入中的任意一个 $x_i$ 替换为 $x'_i$，而保持其他输入不变，函数值的变化幅度是被限制在一个常数 $c_i$ 之内的（有界的）。数学表达为：
    $$
    \sup_{x_1, \dots, x_n, x'_i} |f(x_1, \dots, x_i, \dots, x_n) - f(x_1, \dots, x'_i, \dots, x_n)| \le c_i
    $$
    对于所有的 $i \in [1, n]$ 都成立

  * 如果满足上述条件，那么随机变量 $f(X_1, \dots, X_n)$ 偏离其期望值 $\mathbb{E}[f]$ 的概率上界为，其中 $\epsilon > 0$
    $$
    P(|f(X_1, \dots, X_n) - \mathbb{E}f(X_1, \dots, X_n)| \ge \epsilon) \le 2 \exp\left(-\frac{2\epsilon^2}{\sum_{i=1}^n c_i^2}\right)
    $$

  <img src="./pic/image-20251123124657057.png" alt="image-20251123124657057" style="zoom:50%;" />

  * 令 $f$ 是平均函数，则McDiarmid’s不等式退化为Hoeffding’s不等式

### 4.3 ==Generalization Bound for Finite Hypothesis Space==

有限假设空间的泛化界  $|\mathcal{H}| < 0$ 

> 主要回答：如果我们的备选模型数量（假设空间大小 $|\mathcal{H}|$）是有限的，我们需要多少数据才能保证“训练误差”很好的代表“真实误差”？

**Generalization Bound: Single Hypothesis**

* 对于任何**固定**的假设 $h$，由于数据是随机采样的，训练误差 $\hat{\mathcal{E}}(h)$ 会在真实误差 $\mathcal{E}(h)$ 附近波动
  $$
  P(|\hat{\mathcal{E}}(h) - \mathcal{E}(h)| \ge \epsilon) \le 2 e^{-2n\epsilon^2}
  $$

<img src="./pic/image-20251227150926892.png" alt="image-20251227150926892" style="zoom:33%;" />

<img src="./pic/image-20251123125429424.png" alt="image-20251123125429424" style="zoom: 33%;" />

* 随机性来源：$\mathcal{D}_n$；$h$ 是任意给定的函数

**Generalization Bound: Multiple Hypotheses**

* $h_{\mathcal{D}_n}$：算法利用 $n$ 个数据学出来的模型，有随机性

* 使用一致界 uniform bound：对所有的假设都满足条件
  $$
  P(\exists h \in \mathcal{H}, |\dots| \ge \epsilon) \le \sum_{h \in \mathcal{H}} 2 e^{-2n\epsilon^2} = 2|\mathcal{H}| e^{-2n\epsilon^2}
  $$

**Generalization Bound: Finite Hypothesis Space** 泛化误差界：期望误差的上界

<img src="./pic/image-20251123130251126.png" alt="image-20251123130251126" style="zoom: 40%;" />
$$
\mathcal{E}(h) \le \underbrace{\hat{\mathcal{E}}_{\mathcal{D}_n}(h)}_{\text{Training Error}} + \underbrace{\sqrt{\frac{\ln |\mathcal{H}| + \ln(2/\delta)}{2n}}}_{\text{Complexity Penalty}}
$$

* 参数含义
  * $\mathcal{E}(h)$：期望误差（真实误差，不可知）
  * $\hat{\mathcal{E}}_{\mathcal{D}_n}(h)$：经验误差（训练误差，可知）
  * $n$：训练样本数量
  * $|\mathcal{H}|$：假设空间的大小（模型数量）
  * $\delta$：容忍“坏情况”发生的概率上限

<img src="./pic/image-20251123130335894.png" alt="image-20251123130335894" style="zoom: 67%;" />

<img src="./pic/image-20251123130425961.png" alt="image-20251123130425961" style="zoom: 33%;" />

* 公式右边的第二项 $\sqrt{\frac{\ln |\mathcal{H}| + \ln(2/\delta)}{2n}}$ 被称为复杂度惩罚项 (Complexity Term)。它揭示了机器学习中的几个核心权衡
  * 样本量 $n$
    * $n$ 在分母上。数据量越大，惩罚项越小，训练误差就越接近真实误差，泛化能力越强。
    * 收敛速度是 $O(1/\sqrt{n})$
  * 模型复杂度 $|\mathcal{H}|$
    * $|\mathcal{H}|$ 在分子上。备选模型越多（模型越复杂），惩罚项越大，泛化界越松（越容易过拟合）
    * 奥卡姆剃刀原理
    * $\log_2 |\mathcal{H}|$ 刻画假设空间的比特数，编码长度；模型需要的编码越长（越复杂），需要的训练数据就越多
* 局限：该界限仅适用于 $|\mathcal{H}|$ 有限的情况

**PAC Learnability**

* 有限假设空间的 PAC 可学习性定理：任意有限假设空间是 PAC-可学习的。Any finite hypothesis space (as a priori) is PAC-learnable.

<img src="./pic/image-20251123132903067.png" alt="image-20251123132903067" style="zoom: 33%;" />

* C：正确，不能保证概率1
* D：错误。降低模型的复杂度，假设空间变小，近似误差增大

### 4.4 Generalization Bound for Infinite Hypothesis Space

无限假设空间的泛化界

>这一部分主要解决了一个核心矛盾：大多数现代机器学习模型（如线性回归、神经网络）的参数空间是连续的，这意味着假设空间大小 $|\mathcal{H}|$ 是无限的。
>
>如果直接套用有限假设空间的泛化界公式 $\sqrt{\frac{\ln|\mathcal{H}|}{2n}}$，结果是无穷大，没有任何意义.
>
>为了解决这个问题，引入一套层层递进的复杂度度量体系，用来衡量无限假设空间的“有效大小”。这套体系的逻辑链条是：
>
>Rademacher 复杂度 $\to$ 成长函数 (Growth Function) $\to$ VC 维 (VC Dimension)

**Infinite Hypothesis Space**

* 通过对数据的拟合能力的测量，来衡量假设空间的大小
* 衡量拟合能力：对分 Dichotomy
  * 对于 $n$ 个数据点，每一个可能的分类结果被称为一个“对分”
  * 对于 $n$ 个点，最多只有 $2^n$ 种可能的对分（所有二分类的标注的可能性）
  * 直观理解：一个假设空间越复杂，它能实现的对分数量就越多。如果它能实现所有可能的 $2^n$ 种对分，说明它极其复杂，甚至能拟合任意噪声
*  打散 Shattering
  * 定义：如果假设空间 $\mathcal{H}$ 能够对一组 $n$ 个数据点实现所有可能的 $2^n$ 种对分（即无论你怎么给这 $n$ 个点打标签，$\mathcal{H}$ 里总能找到一个函数把它分对），我们就说 $\mathcal{H}$ 打散（Shatters） 了这组数据
  * 能打散的数据集越大，说明假设空间越强大（复杂度越高）

#### 4.4.1 ==Rademacher Complexity==

> 直观思想：如果一个模型非常复杂（能力很强），它应该能拟合任意的数据，甚至包括纯随机的噪声
>
> Rademacher 复杂度通过测量假设空间 $\mathcal{H}$ 拟合随机噪声标签 $\sigma$ 的能力来定义复杂度
>
> - $\sigma_i \in \{-1, +1\}$ 是抛硬币产生的随机标签
> - 如果模型能很好地预测这些随机噪声（即与噪声的相关性高），说明模型太复杂，容易过拟合

**Rademacher Complexity** 拉德马赫复杂度

* 经验拉德马赫复杂度

  <img src="./pic/image-20251123134342169.png" alt="image-20251123134342169" style="zoom:40%;" />

  * 具有随机性，取决于 $n$ 条样本（从 $\mathcal{D}_n$ 中随机采样得到的）

* 期望拉德马赫复杂度

  <img src="./pic/image-20251123134405604.png" alt="image-20251123134405604" style="zoom: 40%;" />

  * 我们希望：期望拉德马赫复杂度接近1，表示将数据打散，拟合能力好

* 通用定义

  给定一个包含 $n$ 个样本的数据集 $S = \{z_1, z_2, \dots, z_n\}$，$\sigma_i$ 为独立同分布的 Rademacher 随机变量，满足 $P(\sigma_i = 1) = P(\sigma_i = -1) = 1/2$ 

  函数空间 $\mathcal{H}$ 在该样本集上的 **经验 Rademacher 复杂度**

  $$
  \hat{\mathcal{R}}_S(\mathcal{H}) = \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i h(z_i) \right]
  $$
  
  **期望 Rademacher 复杂度**
  $$
  \mathcal{R}_n(\mathcal{H}) 
  = \mathbb{E}_{S \sim D^n} \left[ \hat{\mathcal{R}}_{S_n}(\mathcal{H}) \right]
  = \mathbb{E}_{S_n \sim D^n} \mathbb{E}_{\boldsymbol{\sigma}} \left[ \sup_{h \in \mathcal{H}} \frac{1}{n} \sum_{i=1}^n \sigma_i h(z_i) \right]
  $$

* 定理：拉德马赫复杂度是 $n$ 上的减函数

  <img src="./pic/image-20251123134722892.png" alt="image-20251123134722892" style="zoom: 40%;" />

  * 理解：$n+1$ 条样本比 $n$ 条样本更难打散，拉德马赫复杂度更小（拟合能力差）

* 拉德马赫复杂度是空间 $\mathcal{G}$ 的增函数


<img src="pic/image-20251125103655865.png" alt="image-20251125103655865" style="zoom: 67%;" />

**Rademacher Complexity Bound**

<img src="./pic/image-20251123192836505.png" alt="image-20251123192836505" style="zoom: 33%;" />

* 泛化与优化不同的地方：泛化只要求空间 $\mathcal{G}$ 是有界函数族， 函数 $g$ 是有界函数（对函数的性质没有什么要求）

**Function Space $\mathcal{G}$ for 01-Loss**

<img src="./pic/image-20251123194832489.png" alt="image-20251123194832489" style="zoom: 33%;" />

* 损失函数空间的拉德马赫复杂度 与 机器学习假设空间的拉德马赫复杂度 的关系

**Rademacher Complexity Bound**  基于 Rademacher 复杂度的泛化界

<img src="./pic/image-20251123194914151.png" alt="image-20251123194914151" style="zoom: 40%;" />

* 描述了二分类问题中（$y \in \{-1, +1\}$），模型的真实误差 (Expected Error) $\mathcal{E}_D(h)$ 的上界
* 意义：解释了为什么无限假设空间也是可学习的

<img src="./pic/image-20251227161108601.png" alt="image-20251227161108601" style="zoom:33%;" />

* 困难：计算经验 Rademacher 复杂度，指数级 $2^n$ 增长，复杂度过高
* 需要一个更容易计算的组合度量 (combinatorial measure) 来近似 Rademacher 复杂度
  * 成长函数 (Growth Function) 和 VC 维 (VC-Dimension)
  * 它们是 Rademacher 复杂度的组合学上界，且更容易计算

#### 4.4.2 Growth Function（不要求）

<img src="./pic/image-20251123195842678.png" alt="image-20251123195842678" style="zoom: 33%;" />

* 定义：假设空间 $\mathcal{H}$ 在任意 $n$ 个数据点上能产生的最大不同二分类结果的数量
  * 衡量了模型在 $n$ 个点上的“表现力”或“自由度”
* 性质：$\Pi_{\mathcal{H}}(n) \le 2^n$

<img src="./pic/image-20251123200135257.png" alt="image-20251123200135257" style="zoom:33%;" />

* $\Pi_{\mathcal{H}}(n) = 2^n$ ，打散

**Massart’s Lemma**

<img src="./pic/image-20251227161421523.png" alt="image-20251227161421523" style="zoom:33%;" />

* 含义：$A$ 这个集合越大，包含了尽量多不同的排列，上界越大

**Growth Function & Rademacher Complexity**

<img src="./pic/image-20251123200411234.png" alt="image-20251123200411234" style="zoom: 33%;" />

* 含义：拉德马赫复杂度与增长函数之间界的关系

**Growth Function Bound**

<img src="./pic/image-20251123200719114.png" alt="image-20251123200719114" style="zoom:40%;" />

* 结论：只要成长函数 $\Pi_{\mathcal{H}}(n)$ 是多项式级别的（例如 $n^d$），那么 $\ln \Pi_{\mathcal{H}}(n) \approx d \ln n$。当 $n \to \infty$ 时，$\sqrt{\frac{d \ln n}{n}} \to 0$，从而保证了泛化误差收敛，确立了学习的有效性

<img src="./pic/image-20251123200808933.png" alt="image-20251123200808933" style="zoom: 33%;" />

* 统计这些组合的数量（即成长函数）比统计假设的数量更本质，它反映了模型的有效复杂度
  * 这 $n$ 个数据点上能产生多少种不同的标签组合（Output Combinations）

#### 4.4.3 Vapnik-Chervonenkis Dimension

VC-dimension  VC-dim  VC-维

<img src="./pic/image-20251123201306814.png" alt="image-20251123201306814" style="zoom: 40%;" />

* 衡量：假设空间所能打散的最大的数据集，有多大；能打散的数据点的个数

<img src="./pic/image-20251123201332092.png" alt="image-20251123201332092" style="zoom:40%;" />

* 能打散某个大小为 $n$ 的数据集；无法打散所有大小为 $n+1$ 的数据集

**VC-dimension: Hyperplanes**

<img src="./pic/image-20251123201552607.png" alt="image-20251123201552607" style="zoom:40%;" />

* $d$ 维线性空间的 VC-维是 $d+1$

**Sauer’s Lemma**

<img src="./pic/image-20251123201702241.png" alt="image-20251123201702241" style="zoom: 33%;" />

* 增长函数与 VC-维界的关系

<img src="./pic/image-20251123201800692.png" alt="image-20251123201800692" style="zoom:33%;" />

* 如果 VC 维 $d$ 是有限的，那么当样本量 $n > d$ 时，模型的行为数量（成长函数）将从指数级爆炸 ($2^n$) 瞬间坍缩为多项式级增长 ($O(n^d)$) 
* 这意味着模型失去了拟合任意噪声的能力，被迫开始学习数据的规律

**VC-Dimension Bound** 基于 VC-维的泛化界

<img src="./pic/image-20251123201934044.png" alt="image-20251123201934044" style="zoom:40%;" />

* 只要 VC 维有限（$d < \infty$），该假设空间就是 PAC 可学习的
* 含义：只要 VC 维 $d$ 有限，随着数据量 $n \to \infty$，训练误差和真实误差的差距就会趋近于 0
* “无限假设空间”依然可以进行有效学习的数学保证

<img src="./pic/image-20251123202007418.png" alt="image-20251123202007418" style="zoom:33%;" />

* A：正确。有限假设空间一定是 PAC-可学习的。只要 VC 维有限（$d < \infty$），该假设空间就是 PAC 可学习的。
* B：正确。Rademacher Complexity越大，表示假设空间打散数据集的能力越强。
* C：错误。拉德马赫复杂度是 $n$ 上的减函数 $\mathcal{R}_{n+1}(\mathcal{G}) \le \mathcal{R}_{n}(\mathcal{G})$ 
  * 理解：$n+1$ 条样本比 $n$ 条样本更难打散，拉德马赫复杂度更小（拟合能力差）
* D：正确，拉德马赫比VC-维更紧。深度学习中使用拉德马赫界更多，传统的线性模型最常用VC-维。
  * VC 维界是“分布无关”（Distribution-independent）的，通常过于宽松（loose），特别是当维度 $d$ 远大于样本量 $n$ 时几乎无效
  * 基于 Rademacher Complexity 的界是“分布依赖”（Distribution-dependent）的，通常更紧凑（tighter）


### 4.5 Generalization Bound for Linear Models（不要求）

<img src="./pic/image-20251227162908789.png" alt="image-20251227162908789" style="zoom:33%;" />

## 5 Decision Tree

### 5.1 Decision Tree

* 非线性模型
* 离散的特征
* 核心思想：通过一系列的“测试”（Tests）将数据递归地划分成更纯的子集。每个内部节点代表一个属性测试，叶节点代表最终的预测值
* 决策边界：决策树产生的决策边界是与坐标轴平行的（Axis-parallel），这意味着它实际上是在特征空间中切分出一块块矩形区域
* 决策树的优点
  * 可解释性 interpretability：保持数据与模型的可解释
  * 泛化性 generaliza to unseen data
    * 一般性，牺牲了特殊性，对一些特殊情况可能不成立
    * 适应数据缺失的情况
* 决策树的顶点，对应一个数据集

<img src="./pic/image-20251227165055080.png" alt="image-20251227165055080" style="zoom:33%;" />

#### 5.1.1 ==ID3 Algorithm==

* 决策树的归纳偏好：希望每一次分裂，得到的子集更加纯粹

**Node Impurity Measures**

<img src="./pic/image-20251202144236230.png" alt="image-20251202144236230" style="zoom: 33%;" />

* 熵（Entropy）：衡量样本集合纯度的指标
  $$
  H(S) = -\sum p_k \log_2 p_k
  $$

  * 最小值为0，需要特殊定义 $0 \log 0 = 0$ ；不确定性越大，熵越高，均匀分布是熵最高的情况（最混乱）
  * 衡量数据不确定性或混乱程度的指标。对于分类问题，熵越低，纯度越高。
  * 该定义的前提：变量是离散的；连续的需要积分

**Information Gain (IG)**

<img src="./pic/image-20251202144538445.png" alt="image-20251202144538445" style="zoom:33%;" />

* 希望熵不断减小 -> 信息增益 Information Gain (IG)
  $$
  Gain(S, A) = H(S) - H(S|A)
  $$

  * 原始熵 - 按照特征 A 分裂后的条件熵
  * ID3 选择信息增益最大的特征进行分裂

**ID3 Algorithm**

<img src="./pic/image-20251202144833932.png" alt="image-20251202144833932" style="zoom:33%;" />

<img src="./pic/image-20251202145300389.png" alt="image-20251202145300389" style="zoom:33%;" />

* 信息增益的缺点：偏好取值较多的特征（例如“身份证号”这种特征，熵降得很快但没有泛化意义）
  * 解决方法：做正则化
* ID3 算法是一种贪心算法，并不能保持生成一棵“最优”的决策树
  * “最优”的定义：决策树能够最好的拟合训练数据，且深度最小

#### 5.1.2 ==C4.5 Algorithm==

* C4.5：对 ID3 算法的工程优化

<img src="./pic/image-20251202145449751.png" alt="image-20251202145449751" style="zoom:33%;" />

**Gain Ratio** 增益率

* 信息增益有归纳偏好：偏好属性取值多的属性进行划分，但有时这样划分没有意义 -> 引入正则化

<img src="./pic/image-20251202145742703.png" alt="image-20251202145742703" style="zoom:33%;" />

* Intrinsic Value：分成的子集的熵

**Attributes with Different Costs**

<img src="./pic/image-20251202145941192.png" alt="image-20251202145941192" style="zoom:33%;" />

* 代价敏感

**Missing Values**

* 有缺失值

  * 方法一：数据修复
    * 如何填充？最大填充（使用众数）
  * 方法二：忽略缺失值，算别的值

* Information Gain with Missing Values

  <img src="./pic/image-20251202150233337.png" alt="image-20251202150233337" style="zoom:33%;" />

  * 计算信息增益，要考虑属性缺失率

* Assign Samples with MissingValues

  <img src="./pic/image-20251202150525168.png" alt="image-20251202150525168" style="zoom:33%;" />

  * 对于缺失的值，未被分类，则按比例划分到已经分类的组中

**Continuous Variables**

* 使用阈值进行分组

  <img src="./pic/image-20251203104602125.png" alt="image-20251203104602125" style="zoom:33%;" />
  
  * 共有 $n-1$ 个阈值，遍历，计算信息增益

**Pre-Pruning**  预剪枝

* 预剪枝：每长一个节点，都检查一下要不要长

<img src="./pic/image-20251203105037787.png" alt="image-20251203105037787" style="zoom:33%;" />

* 检查剪枝前后，准确率的变化

**Post-Pruning**  后剪枝

* 后剪枝：长好了再剪枝

<img src="./pic/image-20251203105102583.png" alt="image-20251203105102583" style="zoom: 33%;" />

**Tree Complexity Regularization**

<img src="./pic/image-20251203105308976.png" alt="image-20251203105308976" style="zoom:33%;" />

* 决策树的损失函数
* 决策树可以写为，结构风险最小化（SRM）的形式
* 决策树的本质，是找到一个贪心的从根节点到叶子节点的递归算法，使得目标函数最小

**Understanding Decision Tree**

<img src="./pic/image-20251203105503931.png" alt="image-20251203105503931" style="zoom:33%;" />

* 决策树学习到了一系列平行于坐标轴的决策面，围成了一系列的区域，每个区域的标签由最大投票决定
* 非线性模型

<img src="./pic/image-20251203105729574.png" alt="image-20251203105729574" style="zoom:33%;" />

**Nonlinear Feature Extraction**

<img src="./pic/image-20251203105738683.png" alt="image-20251203105738683" style="zoom:33%;" />

* 决策树的假设函数，不可微，决策树是不可微的学习算法，无法使用梯度下降
* 优化算法：ID3、C4.5 贪心算法
* 决策树的三要素：假设函数、损失函数、优化算法

<img src="./pic/image-20251203110516152.png" alt="image-20251203110516152" style="zoom:33%;" />

* C 错误。信息增益的计算需要每类的概率，而回归问题中，无法定义每类的概率、每个回归值的概率

#### 5.1.3 Classification and Regression Tree (CART)

> CART（分类与回归树）最大的特点是既能做分类，也能做回归，并且生成的树必须是二叉树

**Classification Tree: Gini Index** 分类树

* 当目标变量是离散类别时，CART 生成分类树

<img src="./pic/image-20251203110857841.png" alt="image-20251203110857841" style="zoom:33%;" />

* 纯度度量：Gini 指数 (Gini Index) 

* CART 不使用熵（Entropy），而是使用 Gini 指数 来衡量节点的不纯度。计算量比对数（log）小，速度更快。

  * 对于包含 $K$ 个类别的样本集合 $D$，若第 $k$ 类样本的比例为 $p_k$，则：
    $$
    Gini(D) = 1 - \sum_{k=1}^K p_k^2
    $$

  * 含义：Gini 值越小，纯度越高（数据越集中在某一类）

  * 分裂准则： 选择特征 $A$ 和切分点 $t$，将数据分为 $D_1$ (满足条件) 和 $D_2$ (不满足条件)。CART 选择使加权 Gini 指数之和最小的分裂
    $$
    \min_{A, t} \left( \frac{|D_1|}{|D|} Gini(D_1) + \frac{|D_2|}{|D|} Gini(D_2) \right)
    $$

**Regression Tree** 回归树

* 当目标变量是连续数值时，CART 生成回归树
* 回归树的目标是将空间划分为若干个单元（区域），使每个区域内的样本尽可能接近该区域的“均值”

<img src="./pic/image-20251203111310117.png" alt="image-20251203111310117" style="zoom:33%;" />

* 预测值： 每个叶节点代表输入空间的一个矩形区域。对于落入该叶节点的新样本，CART 预测的值通常是该节点内所有训练样本目标值 $y$ 的均值

<img src="./pic/image-20251203111321724.png" alt="image-20251203111321724" style="zoom:33%;" />

<img src="./pic/image-20251203111336589.png" alt="image-20251203111336589" style="zoom:33%;" />

* 纯度度量：平方误差 (Squared Error) 衡量节点“纯度”的标准是样本值的方差（或平方误差和）

  * 误差定义：$\sum_{i \in Node} (y_i - \bar{y})^2$，其中 $\bar{y}$ 是该节点样本均值

* 分裂准则： 寻找分裂点 $(j, s)$（第 $j$ 个特征的切分值 $s$），将空间划分为两个区域 $R_1, R_2$，使得两个区域的平方误差之和最小
  $$
  \min_{j, s} \left[ \sum_{x_i \in R_1} (y_i - \bar{y}_1)^2 + \sum_{x_i \in R_2} (y_i - \bar{y}_2)^2 \right]
  $$
  这也被称为最小二乘回归树

**CART Algorithm**

<img src="./pic/image-20251203215847412.png" alt="image-20251203215847412" style="zoom:33%;" />

#### 5.1.4 Generalization Bound（不要求）

<img src="./pic/image-20251209142840702.png" alt="image-20251209142840702" style="zoom:33%;" />

* 拥有 $d$ 个二值特征的决策树 $h: \{0,1\}^d \rightarrow \{0,1\}$ 的 VC 维为 $2^d$

### 5.2 Random Forest

* ==随机森林：使用强学习器（树深、剪枝少，方差大），集成降低方差==
* 集成学习（Ensemble Learning）方法：构建不同的树，做最大投票
* 通过组合多棵决策树的预测结果，来解决单棵决策树容易过拟合（高方差）的问题

#### 5.2.1 Bagging

**自助采样 (Bootstrap Sampling)**

<img src="./pic/image-20251203222308938.png" alt="image-20251203222308938" style="zoom:33%;" />

* Bootstrap  自主采样法：有放回采样，获得不一样的训练集

**聚合 (Aggregating)**

<img src="./pic/image-20251203222454981.png" alt="image-20251203222454981" style="zoom: 33%;" />

* 优势：方差小 $\text{Var}(h_{\text{bag}}) \le \text{Var}(h_{\mathcal{D}_n})$

**Out-of-Bag Validation (OOB)**

* 原理：在进行 Bootstrap 采样时，大约有 36.8% ($1/e$) 的原始样本不会被抽中。这些样本被称为包外样本 (Out-of-Bag examples)
* 用途：对于第 $i$ 个样本，我们可以只用那些没有在训练中使用过该样本的树来对它进行预测，并计算误差。这被称为 OOB Error，它是对泛化误差的一个无偏估计

#### 5.2.2 ==Breiman Algorithm==

<img src="./pic/image-20251203220502638.png" alt="image-20251203220502638" style="zoom:33%;" />

* 自主采样法 Bootstrap samples from training data
* 随机选择 $K$ 个特征
  * 在构建决策树的**每一个节点**进行分裂时，不再遍历所有 $d$ 个特征来寻找最佳分裂点，而是
    * 随机选择一个包含 $k$ 个特征的子集（通常 $k \ll d$，例如 $k=\sqrt{d}$ 或 $k=\log_2 d$）
    * 仅在这个子集中寻找最佳分裂特征

* 决策树的偏差小，方差大（对于不同的样本，稳定性低）
* 为获得更强的决策树，需要降低方差，而随机森林降低了方差

**总结**

* 随机森林 = Bagging（数据随机） + 随机特征选择（特征随机）
* 它通过制造差异化（Diversity）来降低模型的相关性，从而在保持低偏差的同时，极大地降低了方差，是处理高维数据和防止过拟合的利器

<img src="./pic/d13d37611dad712ee72deee8dee462c4.jpg" alt="d13d37611dad712ee72deee8dee462c4" style="zoom: 50%;" />

* D：错误。实际应用中仍然需要适当的剪枝。
  * 单棵树的特性： 不剪枝的决策树通常具有低偏差（Low Bias）但高方差（High Variance），也就是说单棵树极其容易过拟合，泛化能力很差。
  * 随机森林的策略： 随机森林之所以泛化能力强，不是因为单棵树不剪枝，而是尽管单棵树过拟合，通过Bagging（集成平均）的方式抵消了单棵树的高方差。
  * 实际应用： 在实际应用中（例如 scikit-learn 的实现），适当的剪枝（如限制 `max_depth` 或设置 `min_samples_leaf`）依然可以作为超参数调整的手段，用来进一步防止过拟合或减小模型体积。因此，说“不需要剪枝”过于绝对，且混淆了不剪枝的目的（为了保持低偏差）与泛化能力的来源（集成学习）。

## 6 Boosting

* ==使用弱学习器集成，降低偏差==

### 6.1 Ensemble

**集成学习 Ensemble Learning**

* 概念：集成方法通过训练多个学习器并将它们组合起来使用，以此获得比单一学习器更好的性能

* 两大类策略
  1. 并行集成 (Parallel Ensemble)：每个模型独立构建
     * 如 Bagging, Random Forest
     * 核心思想：结合多个“强模型”来**降低方差** (Variance)，从而避免过拟合
  2. 串行集成 (Sequential Ensemble)：模型是按顺序构建的
     - 如 Boosting, XGBoost
     - 核心思想：结合多个“弱模型”来**降低偏差** (Bias)，从而避免欠拟合。每个新模型都试图修正前一个模型的错误
     - 缺点：串行计算，效率低

**Why Ensemble**

<img src="./pic/image-20251209110209583.png" alt="image-20251209110209583" style="zoom:33%;" />

* 集成学习器的期望误差，有一个上界，是 $T$ 的指数函数（指数衰减率）
* 含义：当学习器的个数 $T$ 增大时，误差降低的很快

<img src="./pic/image-20251209110711707.png" alt="image-20251209110711707" style="zoom:33%;" />

* 该定理的假设：学习器是独立的
  * 实际应用中，误差并没有降低的这么快，因为学习器之间不独立，因为假设空间是一样的、训练数据集是同一个
* 改进：提升学习器的多样性，让其尽量不同
  * Bootstrap：随机采样训练数据
  * Boosting：对训练数据集上的每条样本加权重，不同的加权
  * Random subspace：随机采样特征

### 6.2 Boosting

**Weak Learner**

<img src="./pic/image-20251209112522824.png" alt="image-20251209112522824" style="zoom:33%;" />

* 弱学习器：以很大的概率表现得比纯随机猜测稍微好一点点
* 优点：简单

<img src="./pic/image-20251209112536237.png" alt="image-20251209112536237" style="zoom:33%;" />

* 决策树桩 Decision Stump
  * 只有一层的决策树，只选择一个特征和一个阈值进行一次切分

**Boosting**

<img src="./pic/image-20251209112809010.png" alt="image-20251209112809010" style="zoom:33%;" />

* 通过若干个弱学习器，获得一个强学习器

<img src="./pic/image-20251209113204139.png" alt="image-20251209113204139" style="zoom:33%;" />

* 权重：分类效果更好的学习器权重高
* 效果：每加入一个学习器，假设空间就扩大一点

<img src="./pic/image-20251209113357564.png" alt="image-20251209113357564" style="zoom:33%;" />

* 多变量的联合优化问题，实际中优化较困难
* 解决方法：贪心算法

<img src="./pic/image-20251209113436764.png" alt="image-20251209113436764" style="zoom:33%;" />

* Boosting：转化为一个串行优化问题
* 策略：在第 $t$ 轮训练时，我们要固定的前面的所有结果 $f_{t-1}$（视为常数），只优化当前这一个弱分类器 $h_t$ 和它的权重 $\alpha_t$

### 6.3 ==Adaptive Boosting (AdaBoost)==

> AdaBoost 是 Boosting 算法的鼻祖，通过调整样本权重来训练一系列弱分类器

* 自适应提升方法

<img src="./pic/image-20251209114637270.png" alt="image-20251209114637270" style="zoom:33%;" />

* 指数损失函数：相关性 $yf(x)$ 较大时，接近0；相关性较小时，惩罚较大

**AdaBoost Algorithm**

<img src="./pic/image-20251209114917714.png" alt="image-20251209114917714" style="zoom:33%;" />

* $D_t(i)$ 为第 $t$ 轮训练时，第 $i$ 条样本的权重

  * 加权的经验风险最小化

* $Z_t$ 为归一化因子

* 算法流程

  1. 初始化：所有训练样本的权重相等 ($1/n$)

  2. 迭代训练

     - 训练一个基分类器 $h_t$，计算其加权错误率 $\epsilon_t$

     - 计算该分类器的权重 $\alpha_t = \frac{1}{2} \ln \frac{1-\epsilon_t}{\epsilon_t}$ ，越对分类器的权重越高

     - 更新样本权重：==增加被错误分类样本的权重，减少被正确分类样本的权重。==这样下一轮的学习器会更关注“难”样本
       $$
       D_{t+1}(i) \leftarrow \frac{D_t(i) \exp(-\alpha_t y_i h_t(x_i))}{Z_t}
       $$

  3. 最终组合：通过加权投票得出最终结果 $H(x) = \text{sign}(\sum \alpha_t h_t(x))$

<img src="./pic/image-20251209115613688.png" alt="image-20251209115613688" style="zoom:33%;" />

* 样本权重的大小，正比例于集成学习的损失函数的大小
* 动态规划的思想；贪心思想

**Coordinate Descent Explanation**

<img src="./pic/image-20251209115851535.png" alt="image-20251209115851535" style="zoom:33%;" />

* 坐标下降法：交替优化 $\alpha_t, h_t$
* 使用坐标下降法对目标函数进行优化，就得到 AdaBoost 的公式

**AdaBoost Example**

<img src="./pic/image-20251209120055791.png" alt="image-20251209120055791" style="zoom:33%;" />

**Practical Guide**

<img src="./pic/image-20251209120305350.png" alt="image-20251209120305350" style="zoom:33%;" />

<img src="./pic/image-20251209120316808.png" alt="image-20251209120316808" style="zoom:33%;" />

* 优点：简单、高效、有理论保障
* 缺点：使用了指数函数，对困难样本、异常样本不鲁棒（权重大）

<img src="./pic/image-20251209120451832.png" alt="image-20251209120451832" style="zoom:33%;" />

* A 错误，AdaBoost使用了指数损失函数，对离群点不鲁棒
* B 错误，指数损失函数是凸的，经验误差目标函数是凸的，对于凸的，梯度下降/坐标下降找到的都是全局极值
* C 正确
* D 错误，越对的权重越高

#### 6.3.1 Empirical Error Bound（不要求）

<img src="./pic/image-20251209120830543.png" alt="image-20251209120830543" style="zoom:33%;" />

* **经验误差**：关于 $T$ 的指数函数
* 说明 AdaBoost 是一个拟合能力非常强的学习器

#### 6.3.2 Generalization Bound（不要求）

**VC-Dimension Bound**

<img src="./pic/image-20251209121020851.png" alt="image-20251209121020851" style="zoom:33%;" />

* AdaBoost 的 VC 维很大，但很难发生过拟合

**Margin Loss**  间隔损失函数

<img src="./pic/image-20251209121236617.png" alt="image-20251209121236617" style="zoom:33%;" />

**Margin Bound**

<img src="./pic/image-20251209121319403.png" alt="image-20251209121319403" style="zoom:33%;" />

* 最大间隔准则：$\rho$ 更大时，泛化性更强

**Rademacher Complexity Bound**

<img src="./pic/image-20251209121458526.png" alt="image-20251209121458526" style="zoom:33%;" />

### 6.4 Gradient Boosting

> AdaBoost 局限于指数损失，而 Gradient Boosting Machine (GBM) 将其推广到了任意可微的损失函数

* 梯度提升 Gradient Boosting
* Gradient Boosting 的数学本质：在函数空间做梯度下降

<img src="./pic/image-20251209133953280.png" alt="image-20251209133953280" style="zoom: 33%;" />

* 找到一个 $u$ ，使得目标函数最小

<img src="./pic/image-20251209134020380.png" alt="image-20251209134020380" style="zoom:33%;" />

* 把模型在训练集上的预测值向量 $v_t = (f(x_1), \dots, f(x_n))$ （输出结果）看作是我们要优化的“参数”

<img src="./pic/image-20251209134329134.png" alt="image-20251209134329134" style="zoom:33%;" />

* 梯度下降与梯度提升的区别
  * 梯度下降：模型有一组参数 $\theta_t$ ，做参数更新，要求目标函数对学习器参数 $\theta$ 可微
  * 梯度提升：加上一个新的机器学习器，算的是目标函数对 $v$（集成学习的输出，而不是学习器的参数）的函数

**Forward Stagewise Additive Modeling**

<img src="./pic/image-20251209134637438.png" alt="image-20251209134637438" style="zoom:33%;" />

* ==梯度提升 Gradient Boosting 要求损失函数可导，对学习器 $h_t$ 没有要求==
* $h_t$ 是任意的机器学习器，例如回归树

#### 6.4.1 Gradient Boosting Machine (GBM)

> 通过拟合负梯度 (Negative Gradient) 来优化任意可微的损失函数
>
> 如果损失函数是平方误差 (MSE)，负梯度就是 残差 (Residual) = 真实值 - 预测值
>
> * 每一棵新树不是去预测 $y$，而是去预测 $y - \hat{y}_{old}$（即填补前一棵树留下的坑）

**L2 Boosting**

> 当任务是回归（Regression）且使用平方损失 (Squared Loss / L2 Loss) 时，Gradient Boosting 是如何运作的

* 与 L2 Regression 的不同
  * 假设空间不同，L2 Boosting 是非线性的（机器学习器可以是非线性的）

<img src="./pic/image-20251209140159035.png" alt="image-20251209140159035" style="zoom:33%;" />

* 例如，当 $h_t$ 是回归树的时候，找到一个最优的决策树桩，遍历所有的特征中间的阈值，使得两部分的损失函数之和最小

<img src="./pic/image-20251209140517994.png" alt="image-20251209140517994" style="zoom:33%;" />

* 可视化：拟合残差的过程

**Binomial Boosting**

> 当任务是二分类（Binary Classification）且使用 Logistic Loss (逻辑回归损失) 时的情况

<img src="./pic/image-20251209140733563.png" alt="image-20251209140733563" style="zoom:33%;" />

<img src="./pic/image-20251209140805039.png" alt="image-20251209140805039" style="zoom:33%;" />

<img src="./pic/image-20251209140903799.png" alt="image-20251209140903799" style="zoom:33%;" />

* A 错误，要求损失函数必须可导，损失函数 $l$ 对 $v$ 求导
* B 错误，梯度提升不要求目标函数对学习器参数 $\theta$ 可微，例如可以使用决策树
* C 错误，需要正则化来避免过拟合，Gradient Boosting 没有施加显式的正则化，所以效果没那么好 -> XGBoost（在 GBM 的基础上，加入了显式的正则化）
* D 错误，使用偏差大的基学习器，通过集成降低偏差

#### 6.4.2 XGBoost（不要求）

> 在 GBM 的基础上，加入了显式的正则化



## 7 Unsupervised Learning（不要求）



## 8 Reinforcement Learning (I)

### 8.1 Reinforcement Learning

* 强化学习不同于监督学习和无监督学习。它没有“老师”直接告诉你正确答案，而是通过与环境交互，根据奖励 (Reward) 来学习。

* 没有标签数据，只有奖励信号
* 强化学习面向序列决策问题
* 奖励信号可能不是实时的，奖励延迟的系统
  * 反馈是延迟的 (Delayed)：当前的动作可能要很久之后才能体现出好坏（例如下棋，最后一步才定输赢）
* 时间很重要，独立同分布假设往往不成立，因为智能体与环境相互影响
  * 数据是序列化的 (Sequential)：时间非常重要，且数据不是独立同分布的 (i.i.d.)

**Agent and Environment**

<img src="./pic/image-20251219162343274.png" alt="image-20251219162343274" style="zoom:33%;" />

- 在时刻 $t$，Agent 观察到状态 $S_t$ （多模态的），执行动作 $A_t$
- 进入下一个时刻 $t+1$ ，环境反馈下一个状态 $S_{t+1}$ ，可能产生一个奖励信号 $R_{t+1}$
- 目标：最大化累积奖励

**History and State**

* 历史，当前的动作由历史决定
* 引入概念：状态
  * 物理中的概念，数学上的抽象
  * 当前的状态与历史上的观测、行为、奖励等信息有关
  * 与当前动作的决策有关的信息，抽象出来，称作状态，作为一个特征

**Reward**

* 标量
  * 在状态转移时获得
  * 该度量往往是短视的

* 状态如何转移？环境模型，根据物理规律，模拟器
* 目标：最大化累积奖励，而不是瞬时奖励；长期思维

<img src="./pic/image-20251219163309819.png" alt="image-20251219163309819" style="zoom:33%;" />

* 奖励假设：所有的学习目标，都可以被最大化累积奖励来描述
* 奖励信号的正确性，影响智能体的学习

**Observability**  可观测性

<img src="./pic/image-20251219163701055.png" alt="image-20251219163701055" style="zoom:33%;" />

* 智能体眼中的环境状态 $S_t^a$ ，环境真实的状态 $S_t^e$ 
* 完备可观测问题：$O_t = S_t^a = S_t^e$
* 部分可观测问题：$S_t^a \neq S_t^e$

**Components of RL**

<img src="./pic/image-20251219163803824.png" alt="image-20251219163803824" style="zoom:33%;" />

1. 策略：智能体的行为函数
   * 确定策略、随机策略
   * 强化学习的目标：学出策略 policy
2. 价值函数
   * 刻画状态 $s$ 的好坏，$v_{\pi}(s), Q_{\pi}(s,a)$
   * 强化学习的数学模型，强化学习的目标函数
3. 模型：智能体眼里，环境的表达；智能体对环境的认知
   * 刻画世界的状态转移 $P$、奖励 $R$

**Learning and Planning**  学习与规划

* 学习与规划的区别：环境是否已知
* 学习：环境未知，智能体通过与环境交互，不断探索该环境，收集轨迹数据，更新策略
* 规划：环境已知，智能体需要通过计算交互过程中它获得的奖励函数，从而更新策略

### 8.2 Mathematical Framework

#### 8.2.1 Markov Reward Process

**Markov Process (MP)**  马尔可夫过程

<img src="./pic/image-20251219165024870.png" alt="image-20251219165024870" style="zoom:33%;" />

* 马尔可夫性质：转移概率只依赖于上一个时刻
  * 未来只取决于现在，与过去无关
  * 数学定义：$P[S_{t+1} | S_t] = P[S_{t+1} | S_1, ..., S_t]$
  * 这意味着状态 $S_t$ 包含了预测未来所需的所有历史信息
* 时不变性/平稳性：转移概率不随时间变化

**Markov Reward Process (MRP)**

<img src="./pic/image-20251219170513676.png" alt="image-20251219170513676" style="zoom:33%;" />

* 引入奖励与折扣因子
* $\mathcal{R}$ 奖励函数：从当前状态 $s$ 出发，获得的瞬时奖励的期望

**Reward Function**  奖励函数

<img src="./pic/image-20251219171633799.png" alt="image-20251219171633799" style="zoom:33%;" />

* 奖励函数 $\mathcal{R}_s$：从当前状态 $s$ 出发，转移一步得到的瞬时奖励 $R_{t+1}$ 的期望
  $$
  \mathcal{R}_s = \mathbb{E}[R_{t+1}| S_t=s]
  $$
* 衡量短期意义下，状态 $s$ 好不好

**Return**  回报

<img src="./pic/image-20251219172100982.png" alt="image-20251219172100982" style="zoom:33%;" />

* 回报函数 $G_t$ ：刻画 $t$ 时刻之后，未来所可能获得的奖励
  $$
  G_{t} = R_{t+1} + \gamma R_{t+2} + \dots = \sum_{k=0}^{\infty} \gamma^{k} R_{t+k+1}
  $$
* 折扣因子 $\gamma \in [0,1]$ ：指数衰减；越往后的瞬时奖励，越小

  * $\gamma$ 趋近于 0 时，短视；$\gamma$ 趋近于 1 时，长远

* 数学性质：有收敛性

**Value Function ** 价值函数

<img src="./pic/image-20251219172329013.png" alt="image-20251219172329013" style="zoom:33%;" />

* 价值函数 $v(s)$ ：从状态 $s$ 出发，有很多条转移轨迹，计算所有可能的轨迹的回报函数的期望
  $$
  v(s) = \mathbb{E}[G_t | S_t=s]
  $$

* 刻画状态 $s$ 的好坏的统计量

* 瞬时奖励函数 $\mathcal{R}_s = 0$ 时，$v(s)$ 也可能不为0

**Bellman Equation**  贝尔曼方程

<img src="./pic/image-20251219172923155.png" alt="image-20251219172923155" style="zoom:33%;" />

* $v(s) = \mathbb{E}[R_{t+1} + \gamma v(S_{t+1}) | S_t=s]$ 
* 第一步瞬时奖励的平均值 + $\gamma$ 下一个状态的价值的期望（使用大写 $S$ 表示随机性）

<img src="./pic/image-20251219173424732.png" alt="image-20251219173424732" style="zoom:33%;" />

* 模型已知，奖励 $\mathcal{R}$ 、转移矩阵 $\mathcal{P}$ 、折扣因子 $\gamma$ 已知
* 规划问题：可以直接解线性方程组，算出 $v$

<img src="./pic/image-20251219173706038.png" alt="image-20251219173706038" style="zoom: 33%;" />

* 奖励的期望：一步转移，短视
* 价值函数是回报的期望，回报考虑了未来时间上奖励的和，长远的收益

#### 8.2.2 ==Markov Decision Process (MDP)==

>  马尔可夫决策过程

<img src="./pic/image-20251219173903931.png" alt="image-20251219173903931" style="zoom:33%;" />

* 引入了动作
* 一个 MDP 由元组 $\langle \mathcal{S}, \mathcal{A}, \mathcal{P}, \mathcal{R}, \gamma \rangle$ 定义：
  - $\mathcal{S}$ : 有限的状态空间 (State space)
  - $\mathcal{A}$ : 有限的动作空间 (Action space)
  - $\mathcal{P}$ : 状态转移概率 (Transition Probability)
    - $P(s'|s, a) = \mathbb{P}[S_{t+1}=s' | S_t=s, A_t=a]$。表示在状态 $s$ 做动作 $a$ 转移到 $s'$ 的概率
  - $\mathcal{R}$ : 奖励函数 (Reward Function)
    - $R(s, a) = \mathbb{E}[R_{t+1} | S_t=s, A_t=a]$。表示在状态 $s$ 做动作 $a$ 能获得的期望即时奖励
  - $\gamma$ : 折扣因子 (Discount Factor)，$\gamma \in [0, 1]$

**Policy**

<img src="./pic/image-20251219174017959.png" alt="image-20251219174017959" style="zoom:33%;" />

* 策略定义了 Agent 的行为方式。它是从状态到动作的映射
*  $\pi(a|s) = \mathbb{P}[A_t=a | S_t=s]$。在状态 $s$ 下采取动作 $a$ 的概率
* 动作空间上的概率分布
* 时不变假设/平稳性假设：策略不随时间变化，对同一个输入状态，动作分布相同

**Value Function**

<img src="./pic/image-20251219174318907.png" alt="image-20251219174318907" style="zoom: 33%;" />

* **状态价值函数 $v_{\pi}(s)$** ：遵循策略 $\pi$，从状态 $s$ 开始所能获得的期望回报
  $$
  v_{\pi}(s) = \mathbb{E}_{\pi}[G_t | S_t=s]
  $$

* **状态-动作价值函数 $q_{\pi}(s, a)$**：遵循策略 $\pi$，在状态 $s$ 执行动作 $a$，之后继续遵循 $\pi$ 所能获得的期望回报
  $$
  q_{\pi}(s, a) = \mathbb{E}_{\pi}[G_t | S_t=s, A_t=a]
  $$

  * 刻画某一个动作，是否会带来大的价值

* 价值函数是也是策略 $\pi$ 的函数，轨迹中的动作是由智能体策略 $\pi$ 决定的

**Bellman Equation**

<img src="./pic/image-20251219192406429.png" alt="image-20251219192406429" style="zoom:33%;" />

* 贝尔曼方程揭示了价值函数的递归 (Recursive) 结构：当前状态的价值 = 即时奖励 + 折扣后的下一状态价值

  对于状态价值 $v_{\pi}(s)$，其贝尔曼方程为：
  $$
  v_{\pi}(s) = \sum_{a \in \mathcal{A}} \pi(a|s) \left( R(s,a) + \gamma \sum_{s' \in \mathcal{S}} P(s'|s,a) v_{\pi}(s') \right)
  $$

  * 直观理解：
    1. Agent 在状态 $s$ 按照策略 $\pi(a|s)$ 选择动作 $a$
    2. 环境根据 $P(s'|s,a)$ 转移到新状态 $s'$ 并给出奖励
    3. $v_{\pi}(s)$ 就是所有可能分支的概率加权平均

  同理，$q_{\pi}(s, a)$ 的贝尔曼方程为：
  $$
  q_{\pi}(s, a) = R(s,a) + \gamma \sum_{s' \in \mathcal{S}} P(s'|s,a) \sum_{a' \in \mathcal{A}} \pi(a'|s') q_{\pi}(s', a')
  $$

* 求解：对于给定的策略 $\pi$，贝尔曼方程是一组线性方程组。如果状态空间较小，可以直接通过矩阵求逆求解；如果较大，通常使用迭代法（如 Lecture 9 将讲到的动态规划）

#### 8.2.3 Optimal Policy

* 强化学习的目标：获得最优策略

**Optimal Value Function**

<img src="./pic/image-20251219194606689.png" alt="image-20251219194606689" style="zoom:33%;" />

* 价值函数 $v_{\pi}(s)$：状态 $s$ （与动作 $a$）和策略 $\pi$ 的函数
* 最优价值函数 $v_*(s), q_*(s,a)$ ，此时策略 $\pi$ 为最优策略

**Optimal Policy**

<img src="./pic/image-20251219194757422.png" alt="image-20251219194757422" style="zoom:33%;" />

* 严格的偏序关系：对于每一个状态，都能获得更大的价值

**Computing Optimal Policy**

<img src="./pic/image-20251219194934524.png" alt="image-20251219194934524" style="zoom:33%;" />

* 已知最优价值函数，可以得到最优的确定性策略

**Bellman Optimality Equation**  贝尔曼最优方程

<img src="./pic/image-20251219195313993.png" alt="image-20251219195313993" style="zoom:33%;" />

* 最优性（判定条件）：满足了就是最优，最优了才满足
  * 当 $v_*(s) = \max_a q_*(s,a)$ 时，称该策略对应的是最优策略

* 最优价值函数的计算方式，随机初始化，不断迭代，会收敛到最优的 $v$ 或 $q$

<img src="./pic/image-20251219195647698.png" alt="image-20251219195647698" style="zoom: 33%;" />

* 取等号时，取动作 $a$ 的概率为 1；取不等号时，取动作 $a$ 的概率不为 1

<img src="./pic/image-20251228102126433.png" alt="image-20251228102126433" style="zoom:33%;" />

<img src="./pic/image-20251219200215673.png" alt="image-20251219200215673" style="zoom:33%;" />

* 正确：D
* 从 $s_t, a_t$ 出发，所有轨迹的回报的期望，后面所有的部分都对它有影响

### 8.3 Planning for Markov Decision Process

> 规划的方法：策略迭代、价值迭代

#### 8.3.1 ==Policy Iteration==

> 策略迭代 (Policy Iteration) 是一种基于动态规划 (Dynamic Programming) 的方法，用于在已知 MDP 模型（即已知转移概率 $P$ 和奖励 $R$）的情况下寻找最优策略 $\pi^*$
>
> 它的核心思想是将寻找最优策略的过程分解为两个交替进行的步骤：策略评估 (Policy Evaluation) 和 策略提升 (Policy Improvement)
>
> 策略迭代通过不断重复以下两个步骤来工作：
>
> 1. 评估 (Evaluation): 计算当前策略 $\pi$ 到底有多好，即计算该策略下的状态价值函数 $v_\pi(s)$
> 2. 提升 (Improvement): 根据计算出的价值函数，通过贪婪算法 (Greedy) 生成一个新的、更好的策略 $\pi'$
>
> 这个过程会一直重复，直到策略不再发生变化，此时我们就找到了最优策略 $\pi^*$

**Dynamic Programming**

* 动态规划
  * 最优子结构，最优性原理（最优解可以分解为若干个子问题的最优解的递推）
  * 子问题存在重叠，以存代算

* 贝尔曼方程：动态规划的最优子结构

**Planning by Dynamic Programming**

<img src="./pic/image-20251219203126220.png" alt="image-20251219203126220" style="zoom: 33%;" />

* MDP已知
* Prediction 预测，策略评估：输出价值函数 $v$
* Control 控制，策略改进：输出策略 $\pi$

**Policy Iteration**  策略迭代

<img src="./pic/image-20251219203307740.png" alt="image-20251219203307740" style="zoom:33%;" />

* 策略评估 Policy Evaluation  + 策略改进 Policy Improvement
* 定理：评估+改进反复进行，会收敛到最优策略 $\pi_*$

**Policy Evaluation**  策略评估

> 给定一个固定的策略 $\pi$，计算其对应的状态价值函数 $v_\pi(s)$

<img src="./pic/image-20251219203502574.png" alt="image-20251219203502574" style="zoom:33%;" />

* 不断更新 $v(s)$ 直到收敛，最终得到的 $v(s)$ 就是当前策略 $\pi$ 的真实价值 $v_\pi(s)$

**Policy Improvement**  策略改进

> 利用刚才算出的 $v_\pi(s)$，找到一个比 $\pi$ 更好的策略 $\pi'$

<img src="./pic/image-20251219203553997.png" alt="image-20251219203553997" style="zoom:33%;" />

* 考虑一个确定的策略

* 策略改进定理

  * 第一步使用 $\pi'$ 进行动作选择，后续仍使用 $\pi$

  * 一步一步地用 $\pi'$ 改进 $\pi$ ，局部的改进会带来全局的最优

  * 如果每一步都被改进了，有 $v_{\pi}(s) \le v_{\pi'}(s)$

* 贪婪地更新策略，让新策略 $\pi'$ 在每个状态都选择那个能让 $q$ 值最大的动作（确定的策略，该动作概率为1）
  $$
  \pi'(s) = \arg\max_{a \in \mathcal{A}} q_\pi(s, a)
  $$

<img src="./pic/image-20251219203743218.png" alt="image-20251219203743218" style="zoom:33%;" />

#### 8.3.2 Value Iteration

> Value Iteration 的目标是直接计算最优状态价值函数 $v_*(s)$，而不是像策略迭代（Policy Iteration）那样在“评估策略”和“改进策略”之间反复切换

<img src="./pic/image-20251228104248151.png" alt="image-20251228104248151" style="zoom:33%;" />

**总结：Value Iteration vs. Policy Iteration**

- **Policy Iteration**：包含“策略评估”（求解线性方程组或多次迭代）和“策略改进”。通常迭代次数较少，但每一步计算量大。
- **Value Iteration**：可以看作是 Policy Iteration 的一种特殊情况，即策略评估只进行**一次**扫描就立即进行策略改进。它不需要显式地维护策略，直到最后一步才提取策略。

## 9 Reinforcement Learning (II)

> 从已知模型（Planning）过渡到未知模型（Learning），从预测（Prediction）过渡到控制（Control）

### 9.1 Model-free Reinforcement Learning

**Planning**  规划

<img src="./pic/image-20251221162733500.png" alt="image-20251221162733500" style="zoom:33%;" />

* MDP已知
* 条件: 环境模型是已知的，即知道状态转移概率 $\mathcal{P}$ 和奖励函数 $\mathcal{R}$
* 方法: 动态规划 (Dynamic Programming, DP)。Agent 不需要真正去跟环境交互，只需要在脑海中通过计算即可找到最优解（类似下棋时的推演）

**Model-free Reinforcement Learning**

<img src="./pic/image-20251221163309935.png" alt="image-20251221163309935" style="zoom:33%;" />

* 无模型的强化学习：不建模环境，转移矩阵 $\mathcal{P}$ 未知，只有瞬时奖励 $R$

* 情况一：MDP 未知，可以采样经验，用经验去改进策略，并不试图去建模环境
* 情况二：状态空间特别大，则不去建模环境

<img src="./pic/image-20251221163851628.png" alt="image-20251221163851628" style="zoom:33%;" />

* 基于价值的方法：学习价值函数 $q$
* 基于策略的方法：学习策略函数，隐式地学习、最大化价值 $q$ ，直接更新策略 $\pi$

**Approaches to Reinforcement Learning**

* 状态转移过程图，是一棵树；状态转移本质是在MDP中做随机游走，会长出一棵树
* 这棵树，宽度为状态空间中状态的个数，深度为转移次数；非常宽非常深 -> 不能暴力搜索、穷举 NP难

<img src="./pic/image-20251228113611558.png" alt="image-20251228113611558" style="zoom: 50%;" />

* 三种方法
  1. 动态规划 Dynamic Programming：避免了大量的重复计算，动态规划的计算复杂度不是 NP-难；但效率仍不够高，且要求MDP已知
  2. 蒙特卡洛 Monte Carlo：随机采样，计算样本均值，来替代期望值
  3. 时间差分 Temporal-Difference：价值函数的估计

<img src="./pic/image-20251228113646499.png" alt="image-20251228113646499" style="zoom:33%;" />

* bootstrap：自举，左脚踩右脚，基于前面的经验，大大提升了强化学习的采样效率

### 9.2 ==Monte Carlo Method==

> 蒙特卡洛方法：MDP未知，无模型强化学习

**Monte Carlo Method (MC)**

<img src="./pic/image-20251221165509926.png" alt="image-20251221165509926" style="zoom: 33%;" />

* MDP未知，无模型强化学习
* episodic MDP 回合制MDP：轨迹有终点
* 蒙特卡洛方法：样本均值，是期望的无偏估计，但有很高的方差
  * 方差高：因为 $G_t$ 有很大的方差（回报的加权求和；很多个不同的，随机性很大的变量 $R$ 求和）
  * 使用随机的方法，来计算复杂的东西
  * 优点：无偏
  * 缺点：方差大


**Monte Carlo Prediction**

<img src="./pic/image-20251221170200584.png" alt="image-20251221170200584" style="zoom:33%;" />

* 首次访问的蒙特卡洛方法：考虑一条轨迹上，该状态第一次出现的未知，计算该轨迹后续的该状态的遍历次数、回报
* 批处理的方法：使用多条轨迹进行统计计算

<img src="./pic/image-20251221170220836.png" alt="image-20251221170220836" style="zoom:33%;" />

* 多次访问的蒙特卡洛方法，在线的蒙特卡洛方法：一条轨迹上，状态 $s$ 多次出现，每次出现时都更新
* 在线方法，关于平均数计算的在线方法
* 自举 bootstrap，基于之前的估计，来算当前的估计
* 使用增量，更新估计，得到 $V$ 的更好的估计

**Policy Iteration**

<img src="./pic/image-20251221170851884.png" alt="image-20251221170851884" style="zoom:33%;" />

* 策略评估，找到改进方向，进行策略改进
* 如果计算的是关于 $Q_{\pi}(s,a)$ 的估计，则天然的带有策略改进的方向
  * 贪心的改进

* 如果计算的是关于 $V_{\pi}(s)$ 的估计，并没有指定策略改进的方向，因为 $V$ 不是 $a$ 的函数

**Generalized Policy Iteration**

<img src="./pic/image-20251221171024786.png" alt="image-20251221171024786" style="zoom:33%;" />

* 贪心，局部的信息对 $Q$ 做估计，估计不准，会陷入局部极值，小富即安
* 解决方法：引入 $\epsilon$

**Control by $\epsilon$-greedy Policy**  $\epsilon$ 贪心策略

<img src="./pic/image-20251221171555696.png" alt="image-20251221171555696" style="zoom:33%;" />

* 探索-利用的权衡
* $\epsilon$ 作为超参数，刚开始时 $\epsilon$ 大，探索优先，逐渐变小，变成利用优先

**Monte Carlo Control**  蒙特卡洛控制、策略改进

> 目标：获得更好的策略

<img src="./pic/image-20251222133237358.png" alt="image-20251222133237358" style="zoom:33%;" />

* 随机初始化
* Q表，基于表格的强化学习方法：条件为状态有限、动作有限
* 得到贪心的最优动作 $A^*$ （当前意义下的最优动作），使用 $\epsilon$ 贪心，探索利用平衡

**Policy Improvement Theorem**

<img src="./pic/image-20251222133934392.png" alt="image-20251222133934392" style="zoom:33%;" />

* 理论保证：使用 $\epsilon$ 贪心，策略也是持续改进的

**蒙特卡洛策略改进收敛性的保证**

<img src="./pic/image-20251222134220198.png" alt="image-20251222134220198" style="zoom:33%;" />

* 理论上是这样，但实际应用中，所有的状态-动作对很难被遍历很多次，甚至次数可能为0，从而需要泛化性

### 9.3 ==Temporal-Difference Learning==

> 时间差分方法：结合了动态规划 (Dynamic Programming, DP) 和蒙特卡洛方法 (Monte Carlo, MC) 的优点
>
> MDP未知，无模型强化学习：不需要知道环境的动态变化（即转移概率和奖励函数），而是直接通过采样 (Sampling) 经验来学习
>
> * Bootstrapping (自举/自举法)：这是 TD 的核心特征。TD 不需要等到一个 episode（回合）结束才更新价值函数（不像 MC），而是利用**当前的估计值**来更新**当前的估计值**
>   - 即：它用下一步的预测价值 $V(S_{t+1})$ 来辅助计算当前步的价值 $V(S_t)$
>
> **TD(0) 算法 (单步 TD)**
> $$
> V(S_t) \leftarrow V(S_t) + \alpha (R_{t+1} + \gamma V(S_{t+1}) - V(S_t))
> $$
> 其中：
>
> - TD Target (目标)：$R_{t+1} + \gamma V(S_{t+1})$。这是对真实价值 $v_\pi(S_t)$ 的一个估计，利用了真实的即时奖励 $R_{t+1}$ 和对下一状态的估计值
> - TD Error (误差)：$\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$。它代表了当前估计值与更准确的“一步”估计值之间的差距
> - $\alpha$：步长 (Step size) 或学习率。
>
> **对比 Monte Carlo (MC)：**
>
> - 更新时机：MC 必须等到回合结束，获得完整的累计回报 $G_t$ 才能更新；TD 可以在每一步之后立即更新 (Online)，更适合持续性任务 (Continuing tasks) 
> - 方差与偏差：MC 没有偏差 (Unbiased) 但方差大 (High Variance)（因为 $G_t$ 依赖于整个随机路径）；TD 方差较小 (Low Variance) 但有偏差 (Biased)（因为用到了不准确的 $V(S_{t+1})$）
>
> **对比 Dynamic Programming (DP)**：
>
> - DP 利用了 Bootstrapping，但需要完整的环境模型（Model-based），且不进行采样（利用期望）；TD 即利用了 Bootstrapping，又利用了采样（不需要模型） 
>
> **进阶：N-step TD 与 TD($\lambda$)**
>
> 为了平衡 TD(0) 和 MC，课件引入了多步预测的概念。
>
> - **N-step TD**：
>
>   - TD(0) 只看 1 步，MC 看 $\infty$ 步
>   - N-step TD 向前看 $n$ 步：$G_t^{(n)} = R_{t+1} + \gamma R_{t+2} + \dots + \gamma^{n} V(S_{t+n})$ 
>   - ==当 $n=1$ 时就是 TD(0)，当 $n \to \infty$ 时就是 MC==
>
> - **TD($\lambda$)**：
>
>   - **$\lambda$-Return**：为了避免选择具体的 $n$，TD($\lambda$) 通过加权平均的方式融合了所有 $n$-step 的回报。权重随着步数增加按 $(1-\lambda)\lambda^{n-1}$ 衰减
>
>   - 前向视图 (Forward-view)：理论上需要看完整个未来才能计算，不实用
>   - 后向视图 (Backward-view) 与 资格迹 (Eligibility Traces)：这是 TD($\lambda$) 的高效实现方式。它维护一个资格迹 $E_t(s)$，用来记录某个状态在近期被访问的频率和时间
>     - 更新公式：$E_t(s) = \gamma \lambda E_{t-1}(s) + 1(S_t=s)$ 
>     - 这解决了“信用分配 (Credit Assignment)”问题，即判定是最近的状态还是频繁出现的状态导致了当前的奖励 
>
> **总结**：Temporal-Difference Learning 是强化学习中非常核心的算法，它通过**自举 (Bootstrapping)** 实现了在线、低方差的学习。它既不需要环境模型（像 MC），又不需要等到回合结束（像 DP），是后续 Sarsa 和 Q-learning 等控制算法的基础。

**Temporal-Difference Learning (TD)**

<img src="./pic/image-20251222134356403.png" alt="image-20251222134356403" style="zoom:33%;" />

* 刻画了从 $t$ 到 $t+1$ 的一个转移步 step
* 贝尔曼方程
  $$
  v(s) = \mathbb{E}[G_{t} | S_{t}=s] = \mathbb{E}[R_{t+1} + \gamma v(S_{t+1}) | S_{t}=s]
  $$

  * 自助法 bootstrap：$v$ 的下一个估计，依赖于 $v$ 的上一个估计
  * 只需要经过一个step，就可以计算价值函数的估计
  * 可以应用于连续学习的情况，不需要轨迹结束
* 优点：方差小，$v$ 是一个均值，随着学习随机性降低
* 缺点：偏差大，有偏估计
* TD Target：$R_{t+1} + \gamma V(S_{t+1})$

  * 这是对真实价值 $v_\pi(S_t)$ 的一个估计，利用了真实的即时奖励 $R_{t+1}$ 和对下一状态的估计值
  * 根据过去，去预测未来的，数学形式化

* TD Error：$\delta_t = R_{t+1} + \gamma V(S_{t+1}) - V(S_t)$

  * 它代表了当前估计值与更准确的“一步”估计值之间的差距


**Temporal-Difference Prediction**

<img src="./pic/image-20251222135015687.png" alt="image-20251222135015687" style="zoom:33%;" />

* 估计价值函数
* terminal状态，终止状态，从它开始往后没有转移，没有瞬时奖励，terminal出发的轨迹不存在，价值函数为0

#### 9.3.1 ==TD(λ): N-step Bootstrapping==

* 时间差分学习与蒙特卡洛方法的结合 TD(λ)

**N-step Return**

<img src="./pic/image-20251222135234818.png" alt="image-20251222135234818" style="zoom:33%;" />

* 考虑 $n$ 步回报
* $G_t^{(1)}$ 方差最小，偏差最大；$G_t^{(\infin)}$ 方差最大，偏差最小

**N-step Temporal-Difference Prediction**  $n$ 步的时间差分学习

<img src="./pic/image-20251222135625717.png" alt="image-20251222135625717" style="zoom:33%;" />

* $n$ 为超参数，需要配置，权衡偏差和方差
* 计算 $n$ 步回报，将 $n$ 步回报作为 TD-target 进行学习
* 缺点：需要轨迹是结束的；复杂性较高，$n$ 步，每一步对应一对 $S, A, R$ ，需要保存 $n$ 步的状态的特征

**λ-Return**

<img src="./pic/image-20251222140053209.png" alt="image-20251222140053209" style="zoom:33%;" />

* 均摊的思想：如何将往后看 $n$ 步获得的信息，均摊到往后看 1 步的信息？
* 指数函数的加权，以 $\lambda$ 为公比的等比数列，加权求和，从而可以均摊
* $G_t^{(\lambda)}$ 和 $G_t^{(n)}$ 在数学形式上不相等，但对 $G_t^{(\lambda)}$ 和 $G_t^{(n)}$ 求期望，都是价值函数
* 学习到的价值函数，期望意义上是一样的；但在学习路径上，学到的局部价值函数是不一样的，因为是根据不同的目标学出来的

**TD(λ): Forward-View**

<img src="./pic/image-20251222140318918.png" alt="image-20251222140318918" style="zoom:33%;" />

*  $G_t^{(n)}$ ：往后看 $n$ 步

**Eligibility Trace**  资格迹

> 资格迹：一个状态被访问得越**频繁**，或者离当前时刻越**近**，它对当前错误的“责任”就越大，它的“资格”就越高 

* 资格迹
* 指数滑动平均

<img src="./pic/image-20251222142212771.png" alt="image-20251222142212771" style="zoom:33%;" />

* 资格迹 $E_t(s)$ 是一个与每个状态 $s$ 关联的临时记录变量

  * 初始值：$E_0(s) = 0$ 

  * 更新公式 (累积型资格迹)： 对于每一个时间步 $t$，所有状态的资格迹按以下方式更新
    $$
    E_t(s) = \gamma \lambda E_{t-1}(s) + \mathbf{1}(S_t = s)
    $$

    * $\gamma$：折扣因子 (Discount factor)
    * $\lambda$：迹衰减参数 (Trace-decay parameter)，$\lambda \in [0, 1]$
    * $\mathbf{1}(S_t = s)$：指示函数。如果当前时刻 $t$ 处于状态 $s$，则加 1（增加资格）；否则为 0

  * 这意味着，每当访问一个状态，它的资格迹就会增加（体现**频率**）；而如果没访问该状态，它的资格迹就会随着时间按 $\gamma \lambda$ 的速率指数衰减（体现**近因**）

* 资格迹是 **TD($\lambda$)** 算法实现“后向视图 (Backward View)”的关键工具，它统一了 TD 和 MC：

  - ==当 $\lambda = 0$ (TD(0))==：$E_t(s)$ 只在当前状态为 1，其他为 0。更新只基于当前的一步预测。这是标准的 **One-step TD**
  - ==当 $\lambda = 1$ (Monte Carlo)==：资格迹衰减很慢（仅受 $\gamma$ 影响），更新会一直回溯到回合开始。这等价于 Monte Carlo 方法
  - 当 $0 < \lambda < 1$ (TD($\lambda$))：它介于两者之间，既能利用多步的未来信息，又能在线更新

**TD(λ): Backward-View**

<img src="./pic/image-20251222142353438.png" alt="image-20251222142353438" style="zoom:33%;" />

* 所有的历史上的状态 $s$ 的资格迹都需要衰减 $\gamma \lambda$ 倍
* 在线更新 online
* 直观理解：当你在这步犯了一个错（TD Error $\delta_t$），你不仅责怪当前这步，还要按比例责怪过去导致你走到这一步的所有状态。$E_t(s)$ 就是这个“责怪比例”

<img src="./pic/image-20251222142723787.png" alt="image-20251222142723787" style="zoom: 33%;" />

* C：错误，使用资格迹来降低偏差

#### 9.3.2 ==Sarsa: On-policy TD Control==

* 时间差分学习：左脚踩右脚；在线，增量式更新的学习方法；不要求轨迹结束
* 拓展：将时间差分学习作用在 $Q(S, A)$ 上

<img src="./pic/image-20251222142924090.png" alt="image-20251222142924090" style="zoom:33%;" />

**Sarsa: On-Policy TD Control**

<img src="./pic/image-20251222143025622.png" alt="image-20251222143025622" style="zoom:33%;" />

* 考虑有限的状态-动作，$Q$ 是一个表，随机初始化，terminal为0
* 在表中不断维护 $Q$，table look-up 方法
* 同策略方法 On-policy，由这个策略来收集数据，用于更新这个策略；不考虑别的数据的影响

**N-step Sarsa**

<img src="./pic/image-20251222143307050.png" alt="image-20251222143307050" style="zoom:33%;" />

* 缺点：无高效算法，无法均摊

**Sarsa(λ): Forward-View**

<img src="./pic/image-20251222143416698.png" alt="image-20251222143416698" style="zoom:33%;" />

**Eligibility Trace**  资格迹

<img src="./pic/image-20251222143501233.png" alt="image-20251222143501233" style="zoom:33%;" />

**Sarsa(λ): Back-View**

<img src="./pic/image-20251222143522348.png" alt="image-20251222143522348" style="zoom:33%;" />

* 维护资格迹矩阵
* 学习率 $\alpha$    TD-Error $\delta$     资格迹 $E(s,a)$

#### 9.3.3 ==Q-learning: Off-policy TD Control==

>  Q-学习，异策略学习方法

**On-policy and Off-policy**

<img src="./pic/image-20251222143741220.png" alt="image-20251222143741220" style="zoom:33%;" />

* 异策略：从别的智能体收集的数据中学习
* Why？从专家、别的智能体的数据学习；使用更加探索的策略收集数据，同时使用贪心的策略更新目标策略

**Off-policy Learning**

<img src="./pic/image-20251222143946579.png" alt="image-20251222143946579" style="zoom:33%;" />

* 将行为策略，与目标策略分离
* 行为策略与环境交互，收集数据，包括瞬时奖励，收集到 $S_t, A_t, R_{t+1}, S_{t+1}$
* 目标策略，在考虑下一个动作时，使用目标策略，方向使用 $A'$

**Q-learning: Off-Policy TD Control**

<img src="./pic/image-20251222144233374.png" alt="image-20251222144233374" style="zoom:33%;" />

* 目标策略是关于 $Q$ 的贪心策略，最大化地利用当前数据
* 行为策略是关于 $Q$ 的 $\epsilon$-贪心策略，收集到更多样性的数据

<img src="./pic/image-20251222144245134.png" alt="image-20251222144245134" style="zoom: 33%;" />

* 使用 $\epsilon$ - 贪心策略，采样动作 $A$
* 更新 $Q$ 时，使用**贝尔曼最优方程**进行更新，取最优的动作进行更新（使用目标策略选择的动作）
* 实际上 $A'$ 没有被执行（脑补的局部意义下的最优动作），只需要更新状态 $S$

<img src="./pic/image-20251222144445656.png" alt="image-20251222144445656" style="zoom:33%;" />

* A：错误。SARSA为同策略学习，Q学习为异策略学习
* Q学习倾向于对价值函数产生过高的估计，贝尔曼最优方程中，取最大值 $a$ ，过高，且 $Q$ 是有偏估计，误差会累加

#### 9.3.4 Stochastic Approximation Theorem（不要求）

* 随机逼近定理，强化学习的数学理论保证，优化定理

<img src="./pic/image-20251222144712539.png" alt="image-20251222144712539" style="zoom:33%;" />

* 学习率足够小，但又不要太小
* 可以证明，$Q$-学习以概率1收敛到最优 $Q$ 函数 $Q^*$ 

### 9.4 Value Function Approximation（不要求）

* 价值函数的逼近

<img src="./pic/image-20251222144938753.png" alt="image-20251222144938753" style="zoom:33%;" />

* 使用参数化的函数 $\hat{v}(s, \mathbf{w})$ 来近似真实的价值函数，这里的 $\mathbf{w}$ 是权重参数（比如神经网络的权重）
  $$
  \hat{v}(s, \mathbf{w}) \approx v_\pi(s)
  $$

* 优点：泛化性，不要求训练中一定见过 $(s, a)$ ，即使遇到没见过的状态，也可以根据相似状态估计出价值；表格方法不泛化

* 目标

  * 让近似函数 $\hat{v}(s, \mathbf{w})$ 尽可能接近真实价值。通常使用均方误差 (Mean Squared Error, MSE) 作为损失函数 $J(\mathbf{w})$，并使用 随机梯度下降 (SGD) 来更新参数 $\mathbf{w}$

  * 更新公式
    $$
    \mathbf{w} \leftarrow \mathbf{w} + \alpha (Target - \hat{v}(s, \mathbf{w})) \nabla \hat{v}(s, \mathbf{w})
    $$
    其中 $Target$ 可以是蒙特卡洛的回报 $G_t$（无偏但方差大），也可以是 TD 的估计值 $R + \gamma \hat{v}(s', \mathbf{w})$（有偏但方差小）


<img src="./pic/image-20251222145104860.png" alt="image-20251222145104860" style="zoom:33%;" />

* 如果对于每个 $s$ ，对应的 $v$ 知道 -> 回归模型，使用平方损失函数，做梯度更新

**Incremental Prediction**

<img src="./pic/image-20251222145212360.png" alt="image-20251222145212360" style="zoom:33%;" />

* $G_t, G_t^{\lambda}, R + \gamma v$ 的期望都是 $v$
* $R + \gamma \hat{v}$ 有偏
* semi-gradient，stop-grading，部分不计算梯度
* 左脚踩右脚时，更新右脚，对左脚不求梯度

**Incremental Control**

<img src="./pic/image-20251222145558338.png" alt="image-20251222145558338" style="zoom:33%;" />

**The Deadly Triad**  死亡三角

<img src="./pic/image-20251222145745784.png" alt="image-20251222145745784" style="zoom:33%;" />

* Function approximation 逼近：需要神经网络 -> 深度强化学习
* Bootstrapping
* Off-policy training 异策略：拿别人的策略学习
* 对于深度强化学习来说，Off-Policy中只有蒙特卡洛方法有理论保证

**Experience Replay**  经验回放

<img src="./pic/image-20251222145956862.png" alt="image-20251222145956862" style="zoom:33%;" />

* 问题：RL 中的数据是序列产生的，相邻数据高度相关（Correlated），这违背了神经网络训练要求的独立同分布 (i.i.d.) 假设
* 解决：将 Agent 产生的轨迹数据 $(s, a, r, s')$ 存入一个巨大的回放池 (Replay Buffer)。训练时，从池子中随机采样一小批数据（Mini-batch）来更新网络。这打破了数据间的相关性，稳定了训练
* 与环境交互时，保存状态-价值对，在经验的内存、缓存中（经验回放池），sample一个状态-价值对进行更新
* 此时学习不是实时的，有一些延迟，避免灾难性遗忘

**Deep Q-Network (DQN)**

<img src="./pic/image-20251222150037192.png" alt="image-20251222150037192" style="zoom:33%;" />

* 维护经验回放池
* 随机从经验回放池中采样若干条样本
* 小技巧：维护策略网络、价值网络的老的版本    固定目标网络 (Fixed Target Network)
  * 问题：Q-learning 的目标值是 $r + \gamma \max \hat{q}(s', a', \mathbf{w})$。如果在更新 $\mathbf{w}$ 的同时，计算目标的网络也是 $\mathbf{w}$，这就像是“追逐移动的靶子”，容易导致发散
    * Q学习容易产生过高的估计，容易过于乐观
  * 解决：使用两个网络
    * 迭代式算法，使用之前的版本进行估计
    * Main Network ($\mathbf{w}$): 用于评估和选择动作，持续更新
    * Target Network ($\mathbf{w}^-$): 用于计算目标值，参数固定一段时间（比如每 1000 步）才把 $\mathbf{w}$ 复制过来

## 10 Reinforcement Learning (III)

> 针对表格型方法（Tabular Methods）无法处理大规模状态空间（Curse of Dimensionality）的问题。这一讲引入了函数近似 (Function Approximation) 和 深度强化学习 (Deep RL) 的概念。

### 10.1 ==Policy Gradient Method==

> 之前的价值近似方法是先学 $Q$ 值，再根据 $Q$ 值选动作（Indirect）
>
> 策略梯度方法则是直接对策略 $\pi(a|s, \mathbf{\theta})$ 进行参数化，通过调整 $\mathbf{\theta}$ 来最大化期望回报 $J(\mathbf{\theta})$
>
> 优点：可以处理连续动作空间；可以学习随机策略（Stochastic Policy），这在某些非完全信息博弈（如石头剪刀布）中是最优的

**Value-based RL to Policy-based RL**

<img src="pic/image-20251222153038076.png" alt="image-20251222153038076" style="zoom:50%;" />

* 策略参数化方式
* 优点：具有随机探索的能力；在高维或连续的空间中有优势

**Policy Parameterization**  策略参数化

<img src="pic/image-20251222153109890.png" alt="image-20251222153109890" style="zoom:50%;" />

* 对于离散动作空间：Softmax policy
  * 动作空间中的分类，离散动作空间中的概率
* 对于连续动作空间：Gaussian policy

**Policy Gradient**  策略梯度

<img src="pic/image-20251222153417718.png" alt="image-20251222153417718" style="zoom:50%;" />

* 目标函数：性能指标 $J(\theta)$ 越大，智能体性能越好
  * 使用梯度上升更新 $\theta$

* 演员（策略policy）、评委（价值函数）

**Performance Measure**  性能指标

<img src="pic/image-20251222153932009.png" alt="image-20251222153932009" style="zoom:50%;" />

* 回合制的环境（有终局）
  * 合理的性能指标 $J(\theta)$ 的定义：初始状态 $s_0$ 的价值函数，衡量策略 $\pi_{\theta}$ 的水平

* 连续的环境（不断交互）
  * 对于没有明确结束的任务（如机器人持续行走、服务器负载均衡），通常使用平均价值或平均奖励作为度量
  * 没有考虑一条轨迹的回报；只考虑这条轨迹上，每一步的瞬时奖励，计算每一步的平均值

* 与价值函数类似，计算平均值
*  $J(\theta)$ 受以下因素影响：状态的分布、动作的选择；状态的分布、动作的选择同时受到策略参数 $\theta$ 的影响
* 平稳分布：遍历无穷多次时，会收敛
* 遍历性：$s'$ 被访问的概率，是由所有状态 $s$ 会访问它的概率的和，正比例于它被遍历的次数

#### 10.1.1 Policy Gradient Theorem

* 策略梯度：价值函数对策略的梯度
* 动作的选择、状态的分布都会影响性能 $J(\theta)$；同时动作的选择、状态的分布受到策略的参数 $\theta$ 的影响
* 需要估计策略梯度，同时不想引入环境 $P$（无环境模型）

**Policy Gradient Theorem**  策略梯度定理

> 如何计算 $J(\mathbf{\theta})$ 的梯度？

<img src="pic/image-20251222154507206.png" alt="image-20251222154507206" style="zoom:50%;" />

* 直观理解：如果一个动作 $a$ 的 $q$ 值高（它是好的），我们就沿着梯度的方向增加它出现的概率；反之则减少
* 对于可微策略 $\pi_{\theta}(a|s)$ 和 $J(\theta)$，**策略梯度**不依赖状态的分布，正比例于**价值函数 $q$ 和 $\nabla \log \pi$ 的期望**

#### 10.1.2 ==REINFORCE==

> 基于蒙特卡洛的策略梯度算法，它使用实际回报 $v_t$（即 $G_t$）来代替 $Q$ 值

<img src="pic/image-20251222155004053.png" alt="image-20251222155004053" style="zoom:50%;" />

* 将 $q$ 替换为回报函数 $G_t$ ，在期望意义下是相等的
* 在具体实现中是不一样的，$G_t$ 是一条轨迹中的瞬时累加值，方差大
  * 上面一个式子 $q_{\pi}(S_t,A_t)$ 方差小
  * 下面一个式子有 $G_t$，方差大
* REINFORCE算法缺点：==方差非常大==（因为 $G_t$ 受到整条轨迹随机性的影响）

<img src="pic/image-20251222155245346.png" alt="image-20251222155245346" style="zoom:50%;" />

* 考虑其中的一条轨迹（不求期望了），来计算一个 $G_t$

* REINFORCE算法（蒙特卡洛策略梯度）：采样一条轨迹，根据这条轨迹计算回报，用于更新策略

<img src="pic/image-20251222155324163.png" alt="image-20251222155324163" style="zoom:50%;" />

* 需要轨迹结束，$T$ 为终局，轨迹结束才能计算 $G$ ，才能进行学习
* AlphaGo：$T$ 时刻才有奖励，延迟学习。$\gamma=1$ 时，如果一条轨迹赢了，这条轨迹上的每一步的回报都是1，连坐

**REINFORCE with Baseline**

> 改进 (Baseline)：为了减小方差，我们在更新时减去一个基线 $b(s)$（基线 $b(s)$ 只与状态 $s$ 有关，与动作 $a$ 无关，通常取状态价值 $V(s)$）。这不改变梯度的期望，但能显著降低方差。

<img src="pic/image-20251222160004879.png" alt="image-20251222160004879" style="zoom:50%;" />

* 蒙特卡洛策略梯度：无偏估计，但是方差大

* 引入基线，不改变策略梯度，但是可以降方差，提高采样效率
* 使用价值函数的估计 $\hat{v}(S_t, w)$

<img src="pic/image-20251222160030270.png" alt="image-20251222160030270" style="zoom:50%;" />

#### 10.1.3 Actor-Critic

* 演员-评委
* REINFORCE缺点：$G_t$ 方差大
* 解决方法：直接学习 $q$ ， $q$ 是一个方差小的期望

<img src="pic/image-20251222160239287.png" alt="image-20251222160239287" style="zoom:50%;" />

* 如果一个动作 $A$ 的 $q$ 大，则策略向 $A$ 的方向更新
* 蓝：演员；红：评委

**Compatible Function Approximation**

<img src="pic/image-20251222160804330.png" alt="image-20251222160804330" style="zoom:50%;" />

* 兼容性条件：在这两个条件下，是对策略梯度的准确的计算
  * 区别：$\hat{q}$ 与 $q$

* 现实中，条件一很难达到

**One-Step Actor-Critic**

<img src="pic/image-20251222161710124.png" alt="image-20251222161710124" style="zoom:50%;" />

* 学习率 $\alpha^{\theta}, \alpha^{w}$ ，在演员-评委框架中，两个学习率需要匹配
* 初始化：随机初始化 $\theta, w$
* 使用自己的策略 $\pi$ ，采样动作 $A, A'$ 
* 两部分梯度：价值的梯度（与 $w$ 有关，使用最小二乘准则来估计）、策略的梯度（与 $\theta$ 有关）

**Actor-Critic with Eligibility Traces**  使用 n-step return

<img src="pic/image-20251222162249145.png" alt="image-20251222162249145" style="zoom:50%;" />

* 资格迹：新的资格迹 = $\gamma \lambda$ 旧的资格迹 + 梯度
  * 能够控制偏差、方差
* 更新参数 $\theta, w$ （受到历史上所有 $S,A$ 的影响），相当于历史上所有的 $S,A$ 都衰减了 $\gamma \lambda$ 倍
* 参数化，具体的数学形式

**Variants of Policy Gradient**

<img src="pic/image-20251222162940668.png" alt="image-20251222162940668" style="zoom:50%;" />

* $q$ 函数的估计：期望意义下，有很多方法
* 使用策略梯度定理
* 优势函数 $A_{\pi}(S_t,A_t) = q_{\pi}(S_t,A_t) - v_{\pi}(S_t)$ ，对于给定一个状态，动作 $A_t$ 相对于平均值的优势

### 10.2 New Advances

#### 10.2.1 PPO: Proximal Policy Optimization

> PPO 不使用策略梯度定理，使用了重要性采样

**Surrogate Loss**

<img src="pic/image-20251222163540400.png" alt="image-20251222163540400" style="zoom:50%;" />

* 重要性采样
* 使用别人的样本，计算自己的期望
* 策略参数化，$\pi_{\theta}$ 已知，得到**策略梯度**的另一种计算方式

**Step-sizing and Trust Region**

<img src="pic/image-20251222164017175.png" alt="image-20251222164017175" style="zoom:50%;" />

* 在监督学习中，步长可以较大
* 在强化学习中，步长不能太大
* 置信域 Trust Region，$\theta$ 在 $\theta_{\text{old}}$ 的一定范围内

**Trust Region Policy Optimization (TRPO)**  置信域策略优化

<img src="pic/image-20251222164332811.png" alt="image-20251222164332811" style="zoom:50%;" />

* 最大化近似函数 $L(\theta|\theta_{\text{old}})$ （$\theta$ 对应的策略所收集到的轨迹数据的优势函数 $A$ 的无偏估计）
  * 变分方法： $L(\theta|\theta_{\text{old}})$ 是性能指标 $J(\theta)$ 的近似

* $\theta$ 比 $\theta_{\text{old}}$ 新一些，控制 $\theta$ 在 $\theta_{\text{old}}$ 的置信阈内，使用 KL 散度来控制距离

**Proximal Policy Optimization (PPO)**  近端策略优化

<img src="pic/image-20251222165128095.png" alt="image-20251222165128095" style="zoom:50%;" />

* 拉格朗日乘子法，将带约束优化问题转换为不带约束优化问题
* 拉格朗日乘子：$\beta$，一个 $\Delta$ 对应一个 $\beta$
  *  $\Delta$ 越大，置信域越大，约束越弱，拉格朗日乘子 $\beta$ 越小

* 自适应的 $\beta$
  * 如果 $\theta$ 与 $\theta_{\text{old}}$ 差距过大，说明惩罚不够，令 $\beta$ 变大
  * 如果 $\theta$ 与 $\theta_{\text{old}}$ 距离过近，令 $\beta$ 变小


<img src="./pic/image-20251228154704626.png" alt="image-20251228154704626" style="zoom:33%;" />

* 重要性采样的问题：有效样本数变小，样本效率下降
  * 解决方法：裁剪，来控制方差
  * $A>0$ 时，不希望太大，不大于 $1+\epsilon$
  * $A<0$ 时，不希望太小，不小于 $1-\epsilon$


<img src="./pic/image-20251228154820916.png" alt="image-20251228154820916" style="zoom:33%;" />

* 计算 $A(s,a)$ 需要两个神经网络，分别计算 $q(s,a), v(s)$ 
* 训练代价大

**Group Relative Policy Optimization (GRPO)**

<img src="./pic/image-20251228155024442.png" alt="image-20251228155024442" style="zoom:33%;" />

* 蒙特卡洛版的PPO
* 通过采样获得 $\hat{A}(s,a)$ ，不需要 value model，每一次需要采样 $G$ 个结果，代入公式算出 $\hat{A}_i$ 

#### 10.2.2 AlphaGo（不要求）



#### 10.2.3 RLHF for ChatGPT（不要求）



### 10.3 Model-based Reinforcement Learning（不要求）

# 作业3: 决策树与提升算法

> 李天笑  软件33  2023012175  tx-li23@mails.tsinghua.edu.cn

## 2 决策树

### 2.1 决策树泛化界

<img src="./pic/2_1.png" style="zoom: 60%;" />

> 一个假设空间 $\mathcal{H}$ 的 VC 维，记为 $VCdim(\mathcal{H})$，是指能够被 $\mathcal{H}$ 打散 (Shatter) 的最大样本集的大小

拥有 $d$ 个二值特征的决策树 $h: \{0,1\}^d \rightarrow \{0,1\}$ 的 VC 维为 $2^d$

由于输入 $x$ 由 $d$ 个二值特征组成，因此输入空间 $\mathcal{X}$ 中所有可能的、互不相同的样本点总数为 $N = 2^d$，以下从 $VCdim(\mathcal{H}) \ge 2^d$ 和  $VCdim(\mathcal{H}) < 2^d + 1$ 两个方向来证明

1.  $VCdim(\mathcal{H}) \ge 2^d$ ，证明存在一个大小为 $2^d$ 的样本集，该假设空间可以将其打散

   对于集合 $S = \mathcal{X}$，即包含了输入空间中所有 $2^d$ 个可能的样本点

   可以构建一棵深度为 $d$ 的完全二叉树，每一层判断一个特征，该树有 $2^d$ 个叶子节点

   $S$ 中 $2^d$ 个样本点中，每个样本点的特征组合是唯一的，则会落入唯一的叶子节点中，且每个叶子节点都对应一个样本

   对于集合 $S$ 上的任意一种标签组合，将每个样本点对应的叶子节点的输出值设置为该样本点的标签

   从而，该决策树可以拟合 $S$ 上的任意标签组合，即 $\mathcal{H}$ 能打散这 $2^d$ 个点，从而有 $VCdim(\mathcal{H}) \ge 2^d$

2. $VCdim(\mathcal{H}) < 2^d + 1$ ，证明对所有的大小为 $2^d + 1$ 的样本集，该假设空间都不能将其打散

   由于输入空间 $\mathcal{X}$ 中共有 $2^d$ 个不相同的点

   在 $2^d + 1$ 条样本中，由鸽巢原理，必定存在两个特征完全一样的点

   此时，若这两个点的标签值不同，则决策树无法正确进行分类，即该假设空间不能将这样的样本集打散

   从而有 $VCdim(\mathcal{H}) < 2^d + 1$

综上，有 $VCdim(\mathcal{H}) = 2^d$ ，即拥有 $d$ 个二值特征的决策树 $h: \{0,1\}^d \rightarrow \{0,1\}$ 的 VC 维为 $2^d$

### 2.2 ID3 决策树算法

#### 2.2.1

<img src="./pic/2_2_1_1.png" style="zoom: 60%;" />

<img src="./pic/2_2_1_2.png" style="zoom: 60%;" />

> 熵函数 $H(D) = -\sum_{k=1}^{K} p_k \log_2 p_k$
>
> 条件熵 $H(D|A) = \sum_{v} \frac{|D_v|}{|D|} H(D_v)$
>
> 信息增益 $Gain(D, A) = H(D) - H(D|A)$

* 共有 50 条样本，其中外出 35 次，不外出 15 次
  $$
  H(D) 
  = -p_+ \log_2 p_+ - p_- \log_2 p_- 
  = -0.7 \log_2(0.7) - 0.3 \log_2(0.3) 
  \approx 0.8813
  $$

* 是否晴天的信息增益

  设特征 $A$ 为是否晴天，它将数据集分为两个子集：$D_{sunny}$ 和 $D_{not\_sunny}$

  对于子集 $D_{sunny}$ ，其中外出 28 次，不外出 6 次，共 34 次
  $$
  H(D_{sunny}) 
  = -\frac{28}{34} \log_2 \frac{28}{34} - \frac{6}{34} \log_2 \frac{6}{34} 
  \approx 0.6723
  $$
  对于子集 $D_{not\_sunny}$ ，其中外出 7 次，不外出 9 次，共 16 次
  $$
  H(D_{not\_sunny}) 
  = -\frac{7}{16} \log_2 \frac{7}{16} - \frac{9}{16} \log_2 \frac{9}{16} 
  \approx 0.9887
  $$
  条件熵 $H(D|A)$ 为
  $$
  H(D|A) 
  = \frac{34}{50} \times 0.6723 + \frac{16}{50} \times 0.9887 
  \approx 0.7736
  $$
  从而可以计算信息增益 $Gain(D, A)$
  $$
  Gain(D, \text{晴天}) 
  = 0.8813 - 0.7736 
  = 0.1077
  $$

* 是否有雪的信息增益

  设特征 $B$ 为是否有雪，它将数据集分为两个子集：$D_{snow}$ 和 $D_{not\_snow}$

  对于子集 $D_{snow}$ ，其中外出 16 次，不外出 2 次，共 18 次
  $$
  H(D_{snow}) 
  = -\frac{16}{18} \log_2 \frac{16}{18} - \frac{2}{18} \log_2 \frac{2}{18} 
  \approx 0.5033
  $$
  对于子集 $D_{not\_snow}$ ，其中外出 19 次，不外出 13 次，共 32 次
  $$
  H(D_{not\_snow}) 
  = -\frac{19}{32} \log_2 \frac{19}{32} - \frac{13}{32} \log_2 \frac{13}{32} 
  \approx 0.9745
  $$
  条件熵 $H(D|B)$ 为
  $$
  H(D|B) 
  = \frac{18}{50} \times 0.5033 + \frac{32}{50} \times 0.9745 
  \approx 0.8049
  $$
  从而可以计算信息增益 $Gain(D, B)$
  $$
  Gain(D, \text{雪}) 
  = 0.8813 - 0.8049 
  = 0.0764
  $$

* 从上述计算中，可得 $Gain(D, \text{晴天}) > Gain(D, \text{雪})$ 
* ID3 算法选择信息增益最大的特征进行分裂，故选择是否晴天作为该 ID3 决策树的根节点的分裂特征

#### 2.2.2

<img src="./pic/2_2_2.png" style="zoom: 60%;" />



#### 2.2.3

<img src="./pic/2_2_3.png" style="zoom:60%;" />



#### 2.2.4

<img src="./pic/2_2_4.png" style="zoom:60%;" />



### 2.3 随机森林

<img src="./pic/2_3_0.png" style="zoom:60%;" />



#### 2.3.1

<img src="./pic/2_3_1.png" style="zoom:60%;" />



#### 2.3.2

<img src="./pic/2_3_2.png" style="zoom:60%;" />



### 2.4 算法最优性

#### 2.4.1

<img src="./pic/2_4_1.png" style="zoom:60%;" />



#### 2.4.2

<img src="./pic/2_4_2.png" style="zoom:60%;" />



### 2.5 代码实验

<img src="./pic/2_5_0.png" style="zoom:60%;" />

#### 2.5.1

<img src="./pic/2_5_1.png" style="zoom:60%;" />



#### 2.5.2

<img src="./pic/2_5_2.png" style="zoom:60%;" />



#### 2.5.3

<img src="./pic/2_5_3.png" style="zoom:60%;" />



#### 2.5.4

<img src="./pic/2_5_4.png" style="zoom:60%;" />



#### 2.5.5

<img src="./pic/2_5_5.png" style="zoom:60%;" />



## 3 提升算法

### 3.1 弱分类器的更新保证

<img src="./pic/3_1_0.png" style="zoom:60%;" />

#### 3.1.1

<img src="./pic/3_1_1.png" style="zoom:60%;" />



#### 3.1.2

<img src="./pic/3_1_2.png" style="zoom:60%;" />



### 3.2 Gradient Boosting Machines

<img src="./pic/3_2_0.png" style="zoom:60%;" />

#### 3.2.1

<img src="./pic/3_2_1.png" style="zoom:60%;" />



#### 3.2.2

<img src="./pic/3_2_2.png" style="zoom:60%;" />



#### 3.2.3

<img src="./pic/3_2_3.png" style="zoom:60%;" />



#### 3.2.4

<img src="./pic/3_2_4.png" style="zoom:60%;" />



#### 3.2.5

<img src="./pic/3_2_5.png" style="zoom:60%;" />



#### 3.2.6

<img src="./pic/3_2_6.png" style="zoom:60%;" />



#### 3.2.7

<img src="./pic/3_2_7.png" style="zoom:60%;" />



## 4 声明

* 使用了 Gemini 辅助理解相关概念

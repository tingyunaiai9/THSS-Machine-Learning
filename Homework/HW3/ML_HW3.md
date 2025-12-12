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
  从而可以计算信息增益 $IG(D, A)$
  $$
  IG(D, \text{晴天}) 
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
  从而可以计算信息增益 $IG(D, B)$
  $$
  IG(D, \text{雪}) 
  = 0.8813 - 0.8049 
  = 0.0764
  $$

* 从上述计算中，可得 $IG(D, \text{晴天}) > IG(D, \text{雪})$ 
* ID3 算法选择信息增益最大的特征进行分裂，故选择是否晴天作为该 ID3 决策树的根节点的分裂特征

#### 2.2.2

<img src="./pic/2_2_2.png" style="zoom: 60%;" />

1. 根节点分裂

   * 根节点共有 24 条样本，其中充气 11 次，不充气 13 次

   $$
   MinError(S) = 11/24 \approx 0.4583
   $$
   
   * 颜色特征的信息增益
   
     * 红色：15 样本，5 正立，10 负立，$MinError(\text{Red}) = 5/15 = 1/3$
   
     * 蓝色：9 样本，6 正立，3 负立，$MinError(\text{Blue}) = 3/9 = 1/3$
   
     * 加权 MinError 为 $\frac{15}{24} \times \frac{1}{3} + \frac{9}{24} \times \frac{1}{3} = 1/3$
   
     * 信息增益
       $$
       IG(\text{Color}) = \frac{11}{24} - \frac{1}{3} = \frac{1}{8} = 0.125
       $$
   
   * 大小特征的信息增益
   
     * 大：18 样本，7 正立，11 负立，$MinError(\text{Large}) = 7/18$
   
     * 小：6 样本，4 正立，2 负立，$MinError(\text{Small}) = 1/3$
   
     * 加权 MinError 为 $\frac{18}{24} \times \frac{7}{18} + \frac{6}{24} \times \frac{1}{3} = \frac{7}{24} + \frac{2}{24} = 3/8 = 0.375$
     
     * 信息增益
       $$
       IG(\text{Size}) = \frac{11}{24} - \frac{9}{24} = \frac{1}{12} \approx 0.0833
       $$
     
   
   * 动作特征的信息增益
   
     * 拉伸：12 样本，5 正立，7 负立，$MinError(\text{Stretch}) = 5/12$
   
     * 下压：12 样本，6 正立，6 负立，$MinError(\text{Dip}) = 1/2$
   
     * 加权 MinError 为 $\frac{12}{24} \times \frac{5}{12} + \frac{12}{24} \times \frac{1}{2} = \frac{5}{24} + \frac{6}{24} = 11/24$
   
     * 信息增益
       $$
       IG(\text{Action}) = \frac{11}{24} - \frac{11}{24} = 0
       $$
   
   * 年龄特征的信息增益
   
     * 成人：12 样本，6 正立，6 负立，$MinError(\text{Adult}) = 1/12$
   
     * 儿童：12 样本，5 正立，7 负立，$MinError(\text{Child}) = 5/12$
   
   
     * 加权 MinError 为 $\frac{12}{24} \times \frac{1}{2} + \frac{12}{24} \times \frac{5}{12} = 11/24$
   
     * 信息增益
       $$
       IG(\text{Age}) = \frac{11}{24} - \frac{11}{24} = 0
       $$
   
   * 综上，$IG(\text{Color})$ 最大，根节点选择颜色特征进行分裂
   
   * 分裂后，决策树如下
   
     ```mermaid
     graph TD
         Root[根节点: 颜色<br>11Yes/13No<br>MinError=0.458]
         
         Root -->|红色| NodeL(待分裂节点<br>Subset: 红色<br>5Yes/10No<br>MinError=0.333)
         Root -->|蓝色| NodeR(待分裂节点<br>Subset: 蓝色<br>6Yes/3No<br>MinError=0.333)
         
         style Root fill:#f9f,stroke:#333,stroke-width:2px
         style NodeL fill:#ffc,stroke:#333,stroke-dasharray: 5 5
         style NodeR fill:#ffc,stroke:#333,stroke-dasharray: 5 5
     ```

2. 红色左子树

   * 该节点中的样本颜色均为红色，共 15 条样本，5 正立，10 负立，$MinError(\text{Red}) = 1/3$。其他特征如下表所示

     | 大小 | 动作 | 年龄 | 是否充气 | 次数 |
     | ---- | ---- | ---- | -------- | ---- |
     | 大   | 拉伸 | 成人 | 否       | 6    |
     | 大   | 拉伸 | 儿童 | 是       | 5    |
     | 大   | 下压 | 儿童 | 否       | 2    |
     | 小   | 下压 | 儿童 | 否       | 2    |

   * 大小特征的信息增益

     * 大：13 样本，5 正立，8 负立，$MinError(\text{Large}) = 5/13$

     * 小：2 样本，0 正立，2 负立，$MinError(\text{Small}) = 0$

     * 加权 MinError 为 $\frac{13}{15} \times \frac{5}{13} + 0 = 1/3$

     * 信息增益
       $$
       IG(\text{Size}) = \frac{1}{3} - \frac{1}{3} = 0
       $$

   * 动作特征的信息增益

     * 拉伸：11 样本，5 正立，6 负立，$MinError(\text{Stretch}) = 5/11$

     * 下压：4 样本，0 正立，4 负立，$MinError(\text{Dip}) = 0$

     * 加权 MinError 为 $\frac{11}{15} \times \frac{5}{11} + 0 = 1/3$

     * 信息增益
       $$
       IG(\text{Action}) = \frac{1}{3} - \frac{1}{3} = 0
       $$

   * 年龄特征的信息增益

     * 成人：6 样本，0 正立，6 负立，$MinError(\text{Adult}) = 0$

     * 儿童：9 样本，5 正立，4 负立，$MinError(\text{Child}) = 4/9$

     * 加权 MinError 为 $0 + \frac{9}{15} \times \frac{4}{9} = 4/15$

     * 信息增益
       $$
       IG(\text{Age}) = \frac{1}{3} - \frac{4}{15} = \frac{1}{15}
       $$

   * 综上，$IG(\text{Age})$ 最大，该节点选择年龄特征进行分裂

   * 分裂后，决策树如下

     ```mermaid
     graph TD
         Root[颜色] -->|红色| NodeAge[年龄]
         Root -->|蓝色| NodeR(待分裂节点: 蓝色子集)
         
         NodeAge -->|成人| Leaf1([叶节点: 否<br>0Yes/6No])
         NodeAge -->|儿童| NodeChild(待分裂节点<br>Subset: 红色+儿童<br>5Yes/4No<br>MinError=4/9)
         
         style Leaf1 fill:#bbf,stroke:#333,stroke-width:2px
         style NodeChild fill:#ffc,stroke:#333,stroke-dasharray: 5 5
     ```

3. 红色左子树的儿童右子树

   * 该节点中的样本颜色均为红色，样本年龄均为儿童，共 9 条样本，5 正立，4 负立，$MinError(\text{Child}) = 4/9$。其他特征如下表所示

     | 大小 | 动作 | 是否充气 | 次数 |
     | ---- | ---- | -------- | ---- |
     | 大   | 拉伸 | 是       | 5    |
     | 大   | 下压 | 否       | 2    |
     | 小   | 下压 | 否       | 2    |

   * 大小特征的信息增益

     * 大：7 样本，5 正立，2 负立，$MinError(\text{Large}) = 2/7$

     * 小：2 样本，0 正立，2 负立，$MinError(\text{Small}) = 0$

     * 加权 MinError 为 $\frac{7}{9} \times \frac{2}{7} + 0 = 2/9$

     * 信息增益
       $$
       IG(\text{Size}) = \frac{4}{9} - \frac{2}{9} = \frac{2}{9}
       $$

   * 动作特征的信息增益

     * 拉伸：5 样本，5 正立，0 负立，$MinError(\text{Stretch}) = 0$

     * 下压：4 样本，0 正立，4 负立，$MinError(\text{Dip}) = 0$

     * 加权 MinError 为 $0$

     * 信息增益
       $$
       IG(\text{Action}) = \frac{4}{9} - 0 = \frac{4}{9}
       $$

   * 综上，$IG(\text{Action})$ 最大，该节点选择动作特征进行分裂

   * 分裂后，决策树如下

     ```mermaid
     graph TD
         Root[颜色] -->|红色| NodeAge[年龄]
         Root -->|蓝色| NodeR(待分裂节点: 蓝色子集)
         
         NodeAge -->|成人| Leaf1([叶节点: 否])
         NodeAge -->|儿童| NodeAction[动作]
         
         NodeAction -->|拉伸| Leaf2([叶节点: 是<br>5Yes/0No])
         NodeAction -->|下压| Leaf3([叶节点: 否<br>0Yes/4No])
         
         style Leaf1 fill:#bbf,stroke:#333,stroke-width:2px
         style Leaf2 fill:#f96,stroke:#333,stroke-width:2px
         style Leaf3 fill:#bbf,stroke:#333,stroke-width:2px
     ```

4. 蓝色右子树

   * 该节点中的样本颜色均为蓝色，共 9 条样本，6 正立，3 负立，$MinError(\text{Blue}) = 1/3$。其他特征如下表所示

     | 大小 | 动作 | 年龄 | 是否充气 | 次数 |
     | ---- | ---- | ---- | -------- | ---- |
     | 大   | 下压 | 成人 | 是       | 2    |
     | 大   | 拉伸 | 儿童 | 否       | 1    |
     | 大   | 下压 | 儿童 | 否       | 2    |
     | 小   | 下压 | 成人 | 是       | 4    |

   * 大小特征的信息增益

     * 大：5 样本，2 正立，3 负立，$MinError(\text{Large}) = 2/5$

     * 小：4 样本，4 正立，0 负立，$MinError(\text{Small}) = 0$

     * 加权 MinError 为 $\frac{5}{9} \times \frac{2}{5} + 0 = 2/9$

     * 信息增益
       $$
       IG(\text{Size}) = \frac{1}{3} - \frac{2}{9} = \frac{1}{9}
       $$

   * 动作特征的信息增益

     * 拉伸：1 样本，0 正立，1 负立，$MinError(\text{Stretch}) = 0$

     * 下压：8 样本，6 正立，2 负立，$MinError(\text{Dip}) = 1/4$

     * 加权 MinError 为 $0 + \frac{8}{9} \times \frac{1}{4} = 2/9$

     * 信息增益
       $$
       IG(\text{Action}) = \frac{1}{3} - \frac{2}{9} = \frac{1}{9}
       $$

   * 年龄特征的信息增益

     * 成人：6 样本，6 正立，0 负立，$MinError(\text{Adult}) = 0$

     * 儿童：3 样本，0 正立，3 负立，$MinError(\text{Child}) = 0$

     * 加权 MinError 为 $0$

     * 信息增益
       $$
       IG(\text{Age}) = \frac{1}{3} - 0 = \frac{1}{3}
       $$

   * 综上，$IG(\text{Age})$ 最大，该节点选择年龄特征进行分裂

   * 分裂后，决策树如下

     ```mermaid
     graph TD
         Root[颜色] -->|红色| NodeAge1[年龄]
         Root -->|蓝色| NodeAge2[年龄]
         
         NodeAge1 -->|成人| Leaf1([否])
         NodeAge1 -->|儿童| NodeAction[动作]
         
         NodeAction -->|拉伸| Leaf2([是])
         NodeAction -->|下压| Leaf3([否])
         
         NodeAge2 -->|成人| Leaf4([是<br>6Yes/0No])
         NodeAge2 -->|儿童| Leaf5([否<br>0Yes/3No])
         
         style Leaf1 fill:#bbf,stroke:#333,stroke-width:2px
         style Leaf2 fill:#f96,stroke:#333,stroke-width:2px
         style Leaf3 fill:#bbf,stroke:#333,stroke-width:2px
         style Leaf4 fill:#f96,stroke:#333,stroke-width:2px
         style Leaf5 fill:#bbf,stroke:#333,stroke-width:2px
     ```

   * 此时，所有叶节点都是纯粹的节点，分裂完毕

* 该决策树最终构建如下

  ```mermaid
  graph TD
      Root[颜色] -->|红色| NodeAge1[年龄]
      Root -->|蓝色| NodeAge2[年龄]
      
      NodeAge1 -->|成人| Leaf1([否])
      NodeAge1 -->|儿童| NodeAction[动作]
      
      NodeAction -->|拉伸| Leaf2([是])
      NodeAction -->|下压| Leaf3([否])
      
      NodeAge2 -->|成人| Leaf4([是])
      NodeAge2 -->|儿童| Leaf5([否])
      
      style Leaf1 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf2 fill:#f96,stroke:#333,stroke-width:2px
      style Leaf3 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf4 fill:#f96,stroke:#333,stroke-width:2px
      style Leaf5 fill:#bbf,stroke:#333,stroke-width:2px
  ```

#### 2.2.3

<img src="./pic/2_2_3.png" style="zoom:60%;" />

* 不能
* 因为课堂上提到的后剪枝策略，指的是根据验证集来评估剪枝前后的泛化性能，从而决定是否要剪枝。而 2.2.2 中构建的决策树，将所有数据都当作了训练集，并没有验证集可以用于进行评估。如果使用训练集进行评估的话，任何剪枝操作都会导致误差增加或不变，无法执行有效的剪枝。

#### 2.2.4

<img src="./pic/2_2_4.png" style="zoom:60%;" />

* 可以使用设定最小信息增益的剪枝策略，设置一个阈值 $\epsilon$ ，在节点分裂时，对于最大的信息增益 $IG_\text{max}$ 进行判断
  * 若 $IG_\text{max} > \epsilon$ ，进行分裂
  * 若 $IG_\text{max} \le \epsilon$ ，不进行分裂

* 2.2.2 中，原本的决策树如下

  ```mermaid
  graph TD
      Root[颜色<br>11Yes/13No] -->|红色| NodeAge1[年龄<br>5Yes/10No]
      Root -->|蓝色| NodeAge2[年龄<br>6Yes/3No]
      
      NodeAge1 -->|成人| Leaf1([否<br>0Yes/6No])
      NodeAge1 -->|儿童| NodeAction[动作<br>5Yes/4No]
      
      NodeAction -->|拉伸| Leaf2([是<br>5Yes/0No])
      NodeAction -->|下压| Leaf3([否<br>0Yes/4No])
      
      NodeAge2 -->|成人| Leaf4([是<br>6Yes/0No])
      NodeAge2 -->|儿童| Leaf5([否<br>0Yes/3No])
      
      style Leaf1 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf2 fill:#f96,stroke:#333,stroke-width:2px
      style Leaf3 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf4 fill:#f96,stroke:#333,stroke-width:2px
      style Leaf5 fill:#bbf,stroke:#333,stroke-width:2px
  ```

* 设定阈值 $\epsilon = 0.1$ 时，进行预剪枝构建的决策树在红色左子树停止分裂，如下图所示

  ```mermaid
  graph TD
      Root[颜色<br>11Yes/13No] -->|红色| Leaf1([否<br>5Yes/10No])
      Root -->|蓝色| NodeAge2[年龄<br>6Yes/3No]
      
      NodeAge2 -->|成人| Leaf2([是<br>6Yes/0No])
      NodeAge2 -->|儿童| Leaf3([否<br>0Yes/3No])
      
      style Leaf1 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf2 fill:#f96,stroke:#333,stroke-width:2px
      style Leaf3 fill:#bbf,stroke:#333,stroke-width:2px
  ```

### 2.3 随机森林

<img src="./pic/2_3_0.png" style="zoom:60%;" />

#### 2.3.1

<img src="./pic/2_3_1.png" style="zoom:60%;" />

> Breiman 算法中，在决策树的每一个内部节点进行分裂时，先随机采样 $K$ 个特征，仅在这 $K$ 个特征中选择最优的分裂特征

* 对于一个节点的单次分裂，某一特征被选中的概率为 $\frac{1}{d}$，未被选中的概率为 $1 - \frac{1}{d}$

* 每棵二叉决策树有 $h$ 个内部节点，即进行 $h$ 次分裂；该随机森林中共有 $t$ 棵树，则共进行了 $t \times h$ 次分裂

* 故可得，某一特定特征从未被选中用于分割的概率为
  $$
  P = (1 - \frac{1}{d})^{t \times h}
  $$

#### 2.3.2

<img src="./pic/2_3_2.png" style="zoom:60%;" />

* 对于一次采样，某一特定样本被选中的概率为 $\frac{1}{n}$，未被选中的概率为 $1 - \frac{1}{n}$

* Bootstrap 采样中，样本是有放回采样的

* 该森林中，共进行了 $t \times m$ 次采样，某一特定样本从未在任何一棵树中被考虑的概率为
  $$
  P = (1 - \frac{1}{n})^{t \times m}
  $$

### 2.4 算法最优性

#### 2.4.1

<img src="./pic/2_4_1.png" style="zoom:60%;" />

* 构造数据如下表

  | A    | B    | C    | Label |
  | ---- | ---- | ---- | ----- |
  | 0    | 0    | 0    | 1     |
  | 1    | 0    | 1    | 0     |
  | 1    | 1    | 0    | 0     |
  | 1    | 1    | 1    | 1     |

* 根据 ID3 算法，构建出的决策树如下

  ```mermaid
  graph TD
      A[A] -->|0| Leaf1(1)
      A -->|1| B[B]
      
      B -->|0| Leaf2(0)
      B -->|1| C[C]
      
      C -->|0| Leaf3(0)
      C -->|1| Leaf4(1)
      
      style Leaf1 fill:#f96,stroke:#333,stroke-width:2px
      style Leaf2 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf3 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf4 fill:#f96,stroke:#333,stroke-width:2px
  ```

* 但是，只根据特征 B 和特征 C，可以直接构建出一棵深度更小的决策树，如下图所示。故 ID3 构建的决策树不是最优的

  ```mermaid
  graph TD
      
      B[B] -->|0| C0[C]
      B -->|1| C1[C]
      
      C0 -->|0| Leaf1(1)
      C0 -->|1| Leaf2(0)
      
      C1 -->|0| Leaf3(0)
      C1 -->|1| Leaf4(1)
      
      style Leaf1 fill:#f96,stroke:#333,stroke-width:2px
      style Leaf2 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf3 fill:#bbf,stroke:#333,stroke-width:2px
      style Leaf4 fill:#f96,stroke:#333,stroke-width:2px
  ```

* ID3 算法不能保证一棵“最优”的决策树，因为 ID3 算法本身是贪心算法，使用了局部最优策略，每一步选择信息增益最高的属性进行分裂，并不能保证全局最优

#### 2.4.2

<img src="./pic/2_4_2.png" style="zoom:60%;" />

* 在梯度提升 Gradient Boosting 中，使用了前向分步算法 Forward Stagewise Algorithm。在第 $t$ 轮迭代时，算法固定之前的模型 $f_{t-1}$ 不变，仅贪心地训练当前的基学习器 $h_t$ 去拟合当前的负梯度（残差），以最小化当前的损失函数，而不是一次性全局优化所有基学习器。这是一种贪心思想。

### 2.5 代码实验

<img src="./pic/2_5_0.png" style="zoom:60%;" />

#### 2.5.1

<img src="./pic/2_5_1.png" style="zoom:60%;" />

> 熵 $H(D) = -\sum_{k=1}^K p_k \log_2(p_k)$

已在 `tree.py` 中的 `compute_entropy` 函数中实现

```python
def compute_entropy(label_array):
    """
    Calulate the entropy of given label list

    :param label_array: a numpy array of labels shape = (n, 1)
    :return entropy: entropy value
    """
    _, counts = np.unique(label_array, return_counts=True)
    probs = counts / len(label_array)
    entropy = -np.sum(probs * np.log2(probs))
    return entropy
```

#### 2.5.2

<img src="./pic/2_5_2.png" style="zoom:60%;" />

> Gini 系数 $Gini(D) = 1 - \sum_{k=1}^K p_k^2$

已在 `tree.py` 中的 `compute_gini` 函数中实现

```python
def compute_gini(label_array):
    """
    Calulate the gini index of label list

    :param label_array: a numpy array of labels shape = (n, 1)
    :return gini: gini index value
    """
    _, counts = np.unique(label_array, return_counts=True)
    probs = counts / len(label_array)
    gini = 1 - np.sum(probs ** 2)
    return gini
```

#### 2.5.3

<img src="./pic/2_5_3.png" style="zoom:60%;" />

已在 `tree.py` 中 `Decision Tree` 类的 `compute_gini` 函数中实现

```python
if best_split_id != None:
    self.is_leaf = False
    # build child trees and set spliting info
    self.split_id = best_split_id
    self.split_value = best_split_value
    # 创建左子树并递归训练
    self.left = DecisionTree(self.split_loss_function, self.leaf_value_estimator, self.depth + 1, self.min_sample, self.max_depth)
    self.left.fit(best_left_X, best_left_y)
    # 创建右子树并递归训练
    self.right = DecisionTree(self.split_loss_function, self.leaf_value_estimator, self.depth + 1, self.min_sample, self.max_depth)
    self.right.fit(best_right_X, best_right_y)
else:
    # set value
    self.is_leaf = True
    self.leaf_value = self.leaf_value_estimator(y)
return self
```

#### 2.5.4

<img src="./pic/2_5_4.png" style="zoom:60%;" />

已在 `tree.py` 中的 `mean_absolute_deviation_around_median` 函数中实现

```python
# 计算中位数
median_val = np.median(y)
# 计算绝对偏差的均值
mae = np.mean(np.abs(y - median_val))
return mae
```

#### 2.5.5

<img src="./pic/2_5_5.png" style="zoom:60%;" />

**使用决策树在二分类问题上的结果**

<img src="pic/2_5_5_DT_entropy.png" style="zoom: 67%;" />

* 可以看出，当决策树的深度增加时，其表示能力增强，能划分出更加复杂的分类区域
* 在 $\text{Depth = 1, 2, 3}$ 时，决策树较简单，模型严重欠拟合，分类任务表现较差
* 在 $\text{Depth = 4, 5}$ 时，决策树能较好地完成二分类问题
* 在 $\text{Depth = 6}$ 时，决策树表现出了过拟合的现象，出现了过于精细的划分，对异常数据敏感



**使用决策树在回归问题上的结果**

<img src="pic/2_5_5_DT_regression.png" style="zoom: 67%;" />

* 当决策树深度增加时，可以表示更加复杂的折线，模型复杂度增加
* 当深度较小，如 $\text{Depth = 1, 2}$ 时，折线较简单，模型欠拟合
* 当 $\text{Depth = 4}$ 时，折线分段数较合理，对数据拟合的较好
* 当 $\text{Depth = 4, 5}$ 时，模型开始对离群点敏感，出现过拟合的表现

## 3 提升算法

### 3.1 弱分类器的更新保证

<img src="./pic/3_1_0.png" style="zoom:60%;" />

#### 3.1.1

<img src="./pic/3_1_1.png" style="zoom:60%;" />

由定义
$$
Z_t = \sum_{i=1}^n D_t(i) \exp(-\alpha_t y_i h_t(x_i))
$$
将样本分为两类

1. 分类正确的样本集合：$Right = \{i : y_i = h_t(x_i)\}$，其中 $y_i h_t(x_i) = 1$，对应项为 $D_t(i) e^{-\alpha_t}$，对应的权重和为 $\sum_{i \in Right} D_t(i) = 1 - \epsilon_t$
2. 分类错误的样本集合：$Wrong = \{i : y_i \neq h_t(x_i)\}$，其中 $y_i h_t(x_i) = -1$，对应项为 $D_t(i) e^{-(-\alpha_t)} = D_t(i) e^{\alpha_t}$，对应的权重和为 $\sum_{i \in Wrong} D_t(i) = \epsilon_t$

代入，有
$$
Z_t = (1 - \epsilon_t) e^{-\alpha_t} + \epsilon_t e^{\alpha_t}
$$
由 $\alpha_t = \frac{1}{2} \ln \left( \frac{1-\epsilon_t}{\epsilon_t} \right)$，利用指数运算性质 $e^{k \ln x} = x^k$，有
$$
e^{\alpha_t} = \exp\left( \ln \left( \frac{1-\epsilon_t}{\epsilon_t} \right)^{1/2} \right) = \sqrt{\frac{1-\epsilon_t}{\epsilon_t}} \\
e^{-\alpha_t} = \exp\left( -\frac{1}{2} \ln \left( \frac{1-\epsilon_t}{\epsilon_t} \right) \right) = \exp\left( \ln \left( \frac{\epsilon_t}{1-\epsilon_t} \right)^{1/2} \right) = \sqrt{\frac{\epsilon_t}{1-\epsilon_t}}
$$
代入，可得
$$
Z_t = (1 - \epsilon_t) \sqrt{\frac{\epsilon_t}{1-\epsilon_t}} + \epsilon_t \sqrt{\frac{1-\epsilon_t}{\epsilon_t}} = 2\sqrt{\epsilon_t(1-\epsilon_t)}
$$

#### 3.1.2

<img src="./pic/3_1_2.png" style="zoom:60%;" />

由 $D_{t+1}$ 的设定
$$
D_{t+1}(i) = \frac{D_t(i) \exp(-\alpha_t y_i h_t(x_i))}{Z_t}
$$
对于分类错误的样本集合 $Wrong = \{i : y_i \neq h_t(x_i)\}$，其中 $y_i h_t(x_i) = -1$，则对于错误样本，有
$$
D_{t+1}(i) = \frac{D_t(i) \exp(-\alpha_t \cdot (-1))}{Z_t} = \frac{D_t(i) e^{\alpha_t}}{Z_t}
$$
则，$h_t$ 关于分布 $D_{t+1}$ 的错误率为
$$
E 
= \sum_{y_i \neq h_t(x_i)} D_{t+1}(i) 
= \sum_{y_i \neq h_t(x_i)} \frac{D_t(i)e^{\alpha_t}}{Z_t} 
= \frac{\epsilon_t e^{\alpha_t}}{Z_t}
$$
将 $\alpha_t = \frac{1}{2} \ln \left( \frac{1-\epsilon_t}{\epsilon_t} \right), Z_t = 2\sqrt{\epsilon_t(1-\epsilon_t)}$ 代入，有
$$
E 
= \frac{\epsilon_t \sqrt{\frac{1-\epsilon_t}{\epsilon_t}}}{2\sqrt{\epsilon_t(1-\epsilon_t)}} 
= \frac{1}{2}
$$
即，$h_t$ 关于分布 $D_{t+1}$ 的错误率为 $\frac{1}{2}$



关于 $h_{t+1} \neq h_t$ 的说明

* AdaBoost 在第 $t+1$ 步会选择在分布 $D_{t+1}$ 上错误率最小的分类器作为 $h_{t+1}$
* $h_t$ 在 $D_{t+1}$ 上的错误率为 $0.5$，也就是相当于随机猜测
* 而希望找到的弱分类器略好于随机猜测，因此，只要弱分类器集合 $\mathcal{H}$ 是有效的，算法必然能找到一个 $h_{t+1}$，其错误率 $\epsilon_{t+1} < 1/2$
* 由此可得， $h_{t+1} \neq h_t$ 

### 3.2 Gradient Boosting Machines

<img src="./pic/3_2_0.png" style="zoom:60%;" />

#### 3.2.1

<img src="./pic/3_2_1.png" style="zoom:60%;" />

1. 令 $f_{0}(\mathbf{x})=0$

2. For $t=1$ to $T$:

   (a) 计算在各个数据点上的梯度 $\mathbf{g}_{t} = \left(\left.\frac{\partial}{\partial \widehat{\mathbf{y}}_{i}} \ell\left(\mathbf{y}_{i}, \widehat{\mathbf{y}}_{i}\right)\right|_{\widehat{\mathbf{y}}_{i}=f_{t-1}\left(\mathbf{x}_{i}\right)}\right)_{i=1}^{n}$

   (b) 根据 $-\mathbf{g}_{t}$ 拟合一个回归模型，$h_{t} = \arg \min _{h \in \mathcal{F}} \sum_{i=1}^{n}\left(h\left(\mathbf{x}_{i}\right)-\left(-g_{t i}\right)\right)^{2}$

   (c) 选择合适的步长 $\alpha_{t}$，最简单的选择是固定步长 $\eta \in(0,1]$

   (d) 更新模型，$f_{t}(\mathbf{x})=f_{t-1}(\mathbf{x})+\alpha_{t} h_{t}(\mathbf{x})$

#### 3.2.2

<img src="./pic/3_2_2.png" style="zoom:60%;" />
$$
g_{ti} = \hat{y}_i - y_i = f_{t-1}\left(\mathbf{x}_{i}\right) - y_i \\
h_t = \arg \min_{h \in \mathcal{F}} \sum_{i=1}^n \left( h(x_i) - (y_i - f_{t-1}(x_i)) \right)^2
$$

#### 3.2.3

<img src="./pic/3_2_3.png" style="zoom:60%;" />
$$
g_{ti} 
= \frac{-y_i e^{-y_i \hat{y}_i}}{1 + e^{-y_i \hat{y}_i}}
= \frac{-y_i}{1 + e^{y_i f_{t-1}(x_i)}} \\
h_t = \arg \min_{h \in \mathcal{F}} \sum_{i=1}^n \left( h(x_i) - \frac{y_i}{1 + e^{y_i f_{t-1}(x_i)}} \right)^2
$$

#### 3.2.4

<img src="./pic/3_2_4.png" style="zoom:60%;" />

已在 `boosting.py` 中 `GradientBoosting` 类的 `fit` 函数中实现

```python
def fit(self, train_data, train_target):
    """
    Fit gradient boosting model
    :param train_data: x
    :param train_target: y
    :return:
    """
    ft = np.zeros(train_data.shape[0])  # f_t(x)
    train_target = train_target.squeeze()
    self.ht = [] # sequence of h_t(x)
    for t in range(self.T):
        rgs = DecisionTreeRegressor(min_samples_split=self.min_sample, max_depth=self.max_depth)
        
        # 计算梯度 g_t
        gt = self.gradient_func(train_target, ft)
        # 拟合负梯度 -g_t
        rgs.fit(train_data, -gt)
        # 保存基模型
        self.ht.append(rgs)
        # 更新整体预测值 ft = ft + eta * h_t(x)
        ft += self.learning_rate * rgs.predict(train_data)

    return self
```

#### 3.2.5

<img src="./pic/3_2_5.png" style="zoom:60%;" />

已在 `boosting.py` 中 `GradientBoosting` 类的 `predict` 函数中实现

```python
def predict(self, test_data):
    # 初始化预测结果 (f_0 = 0)
    result = np.zeros(test_data.shape[0])

    # 累加每个基模型的预测值 f_t(x) = f_{t-1}(x) + learning_rate * h_t(x)
    for tree in self.ht:
        result += self.learning_rate * tree.predict(test_data)

    return result
```

#### 3.2.6

<img src="./pic/3_2_6.png" style="zoom:60%;" />

已在 `boosting.py` 中 `gradient_logistic` 函数中实现

```python
def gradient_logistic(train_target, train_predict):
    return -train_target / (1 + np.exp(train_target * train_predict))
```

#### 3.2.7

<img src="./pic/3_2_7.png" style="zoom:60%;" />

**使用 L2 loss 在二分类问题上的结果**

<img src="pic/3_2_7_GBM_l2.png" style="zoom: 67%;" />

**使用 logistic loss 在二分类问题上的结果**

<img src="pic/3_2_7_GBM_logistic.png" style="zoom:67%;" />

* GBM 在二分类问题上的表现
  * 随着学习器数量的提升，GBM 分类效果逐渐变好
  * 但是在 $\text{n\_estimator} = 100$ 时，使用 L2 loss 的模型出现了过拟合的现象
  * 使用 logistic 损失函数的 GBM 在分类效果上优于使用 L2 损失函数的 GBM。在相同的学习器数量下，logistic 损失函数受到离群点的影响较小，不容易过拟合

**使用 L2 loss 在回归问题上的结果**

<img src="pic/3_2_7_GBM_regression.png" style="zoom:67%;" />

* GBM 在回归问题上的表现
  * 相较于简单的决策树，GBM 在学习器数量相同时，表现较差
  * 不过，GBM 随着学习器数量的上升，效果逐渐变好，且在 $T \le 100$ 的情况下几乎没有表现出过拟合

## 4 声明

* 使用了 Gemini 辅助理解相关概念

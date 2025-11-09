# 作业1: 线性模型和支持向量机

> 李天笑  软件33  2023012175  tx-li23@mails.tsinghua.edu.cn

## 2 线性模型与梯度下降

<img src="./pic/2.png" style="zoom: 80%;" />

### 2.1 特征归一化

<img src="./pic/2_1.png" style="zoom:80%;" />

#### 2.1.1 数据集划分

补全函数 `split_data`，将数据集划分为训练集与测试集。

* 在 `sgd/start_code.py` 中函数 `split_data` 中实现

* 将数据集按照 `split_size` 划分为期望大小的几个集合，返回划分后的列表

  ```python
  def split_data(X, y, split_size=[0.8, 0.2], shuffle=False, random_seed=None):
      """
      对数据集进行划分
  
      Args：
          X - 特征向量，一个大小为 (num_instances, num_features) 的二维 numpy 数组
          y - 标签向量，一个大小为 (num_instances) 的一维 numpy 数组
          split_size - 划分比例，期望为一个浮点数列表，如[0.8, 0.2]表示将数据集划分为两部分，比例为80%和20%
          shuffle - 是否打乱数据集
          random_seed - 随机种子
          
      Return：
          X_list - 划分后的特征向量列表
          y_list - 划分后的标签向量列表
      """
      assert sum(split_size) == 1
      num_instances = X.shape[0]
      if shuffle:
          rng = np.random.RandomState(random_seed)
          indices = rng.permutation(num_instances)
          X = X[indices]
          y = y[indices]
      X_list = []
      y_list = []
      
      # TODO 2.1.1
      start_index = 0
      for size in split_size: # 遍历每个划分比例
          end_index = start_index + int(size * num_instances)
          X_list.append(X[start_index:end_index]) # 划分特征向量
          y_list.append(y[start_index:end_index]) # 划分标签向量
          start_index = end_index
      
      return X_list, y_list
  ```

#### 2.1.2 特征归一化

补全函数 `feature_normalization`，实现特征归一化。

* 在 `sgd/start_code.py` 中函数 `feature_normalization` 中实现

* 取训练集中，每个特征的最大值 $X_{\text{max},j}$ 和最小值 $X_{\text{min},j}$ ，对训练集和测试集中的数据做如下变换，实现特征归一化
  $$
  x_{ij}' = \frac{x_{ij} - X_{\text{min},j}}{X_{\text{max},j} - X_{\text{min},j}}
  $$

  ```python
  def feature_normalization(train, test):
      """将训练集中的所有特征值映射至[0,1]，对测试集上的每个特征也需要使用相同的仿射变换
  
      Args：
          train - 训练集，一个大小为 (num_instances, num_features) 的二维 numpy 数组
          test - 测试集，一个大小为 (num_instances, num_features) 的二维 numpy 数组
      Return：
          train_normalized - 特征归一化后的训练集
          test_normalized - 特征归一化后的测试集
  
      """
      # TODO 2.1.2
  
      # 根据训练集计算每个特征的最小值和最大值
      feature_min = np.min(train, axis=0)
      feature_max = np.max(train, axis=0)
      
      # 计算特征范围
      feature_range = feature_max - feature_min
      
      # 处理范围为零的特征，避免除以零
      # 将范围为零的特征范围设为1，以保持这些特征值不变
      feature_range[feature_range == 0] = 1
  
      # 对训练集与测试集数据进行归一化
      train_normalized = (train - feature_min) / feature_range
      test_normalized = (test - feature_min) / feature_range
  
      return train_normalized, test_normalized
  ```

### 2.2 目标函数与梯度

<img src="./pic/2_2.png" style="zoom:80%;" />

#### 2.2.1 目标函数 $J(\theta)$ 矩阵形式

<img src="./pic/2_2_1.png" style="zoom:80%;" />

$$
J(\theta) 
&=& J_{MSE}(\theta) + \lambda R(\theta) = \frac{1}{m} \sum_{i=1}^{m} (h_{\theta}(x_i) - y_i)^2 + \lambda \theta^T \theta \\
&=& \frac{1}{m} (X\theta - \mathbf{y})^T(X\theta - \mathbf{y}) + \lambda \theta^T \theta \\
&=& \frac{1}{m} ||X\theta - \mathbf{y}||_2^2 + \lambda \theta^T \theta
$$

#### 2.2.2 $J(\theta)$ 计算实现

<img src="./pic/2_2_2.png" style="zoom:80%;" />

* 在 `sgd/start_code.py` 的函数 `compute_regularized_square_loss` 中实现

  ```python
  def compute_regularized_square_loss(X, y, theta, lambda_reg):
      """
      给定一组 X, y, theta，计算用 X*theta 预测 y 的岭回归损失函数
  
      Args：
          X - 特征向量，数组大小 (num_instances, num_features)
          y - 标签向量，数组大小 (num_instances)
          theta - 参数向量，数组大小 (num_features)
          lambda_reg - 正则化系数
  
      Return：
          loss - 损失函数，标量
      """
      # TODO 2.2.2
      m = X.shape[0]  # 样本数量
      predictions = X @ theta  # 预测值
      errors = predictions - y  # 预测误差
      mse_loss = (1 / m) * np.sum(errors ** 2)  # 均方误差损失
  
      reg_term = lambda_reg * (theta @ theta)  # 正则化项
      
      loss = mse_loss + reg_term  
      return loss
  ```

#### 2.2.3 $\nabla_{\theta} J(\theta)$ 表达式

<img src="./pic/2_2_3.png" style="zoom:80%;" />

由 $J(\theta) = J_{MSE}(\theta) + \lambda R(\theta) = \frac{1}{m} ||X\theta - \mathbf{y}||_2^2 + \lambda \theta^T \theta$ ，得
$$
\nabla_{\theta} J(\theta) 
&=& \nabla_{\theta} J_{MSE}(\theta) + \nabla_{\theta} \lambda R(\theta) \\
&=& \nabla_{\theta} \left( \frac{1}{m} ||X\theta - \mathbf{y}||_2^2 \right)+ \nabla_{\theta} \left( \lambda \theta^T \theta \right) \\
&=& \frac{2}{m} X^T (X\theta - y) + 2\lambda\theta
$$

梯度 $\nabla_{\theta} J(\theta)$ 是一个向量，其含义为

* 方向：损失函数 $J(\theta)$ 在当前参数点 $\theta$ 处上升最快（即变化率最大）的方向
* 梯度的模长（大小）表示该方向上损失函数的变化速率
* 机器学习优化中，目标是最小化损失函数 $J(\theta)$ ，而梯度的相反方向（即负梯度方向 $-\nabla J(\theta)$ ），是损失函数在当前点下降最快的方向
* 梯度下降算法使用梯度，迭代更新参数 $\theta \leftarrow \theta - \eta \nabla J(\theta)$ ，逐步降低loss

#### 2.2.4 $\nabla_{\theta} J(\theta)$ 计算实现

<img src="./pic/2_2_4_1.png" style="zoom:80%;" />

<img src="./pic/2_2_4_2.png" style="zoom:80%;" />

* 在 `sgd/start_code.py` 中函数 `compute_regularized_square_loss_gradient` 中实现

  ```python
  def compute_regularized_square_loss_gradient(X, y, theta, lambda_reg):
      """
      计算岭回归损失函数的梯度
  
      参数：
          X - 特征向量，数组大小 (num_instances, num_features)
          y - 标签向量，数组大小 (num_instances)
          theta - 参数向量，数组大小（num_features）
          lambda_reg - 正则化系数
  
      返回：
          grad - 梯度向量，数组大小（num_features）
      """
      # TODO 2.2.4
      m = X.shape[0]  # 样本数量
      predictions = X @ theta  # 预测值
      errors = predictions - y  # 预测误差
      mse_grad = (2 / m) * (X.T @ errors)  # 均方误差梯度
  
      reg_grad = 2 * lambda_reg * theta  # 正则化项梯度
  
      grad = mse_grad + reg_grad
      return grad
  ```

* 调用 `sgd/start_code.py` 中函数 `grad_checker` 进行检查，梯度计算函数实现正确

### 2.3 梯度下降

#### 2.3.1 最速下降

<img src="./pic/2_3_1.png" style="zoom:80%;" />

对于一个可微函数 $J(\theta)$ ，在 $\theta$ 附近的一阶泰勒展开为
$$
J(\theta + \Delta\theta) \approx J(\theta) + (\nabla_{\theta}J(\theta))^T \Delta\theta
$$
取 $\Delta\theta = \eta h$ ，有
$$
J(\theta + \eta h) \approx J(\theta) + (\nabla_{\theta}J(\theta))^T \eta h
$$
得，目标函数值变化的近似表达式为
$$
J(\theta + \eta h) - J(\theta) \approx (\nabla_{\theta}J(\theta))^T \eta h
$$
其中 $\eta > 0$ ，由 $(\nabla_{\theta}J(\theta))^T h = ||\nabla_{\theta}J(\theta)|| \cdot ||h|| \cdot \cos \alpha$ ，其中 $\alpha$ 为向量 $\nabla_{\theta}J(\theta)$ 和 $h$ 的夹角，可得：

当 $h$ 与 $\nabla_{\theta}J(\theta)$ 反向时，目标函数下降最快

假设 $||h|| = 1$，则取 $h = - \frac{\nabla_{\theta}J(\theta)}{||\nabla_{\theta}J(\theta)||}$ ，梯度下降中更新 $\theta$ 的表达式为
$$
\theta_{t+1} = \theta_t - \eta \nabla_{\theta}J(\theta_t)
$$

#### 2.3.2 梯度下降实现

<img src="./pic/2_3_2.png" style="zoom:80%;" />

* 在 `sgd/start_code.py` 中函数 `grad_descent` 中实现

  ```python
  def grad_descent(X, y, lambda_reg, alpha=0.1, num_iter=1000, check_gradient=False):
      """
      全批量梯度下降算法
  
      Args：
          X - 特征向量，数组大小 (num_instances, num_features)
          y - 标签向量，数组大小 (num_instances)
          lambda_reg - 正则化系数，可自行调整为默认值以外的值
          alpha - 梯度下降的步长，可自行调整为默认值以外的值
          num_iter - 要运行的迭代次数，可自行调整为默认值以外的值
          check_gradient - 更新时是否检查梯度
  
      Return：
          theta_hist - 存储迭代中参数向量的历史，大小为 (num_iter+1, num_features) 的二维 numpy 数组
          loss_hist - 全批量损失函数的历史，大小为 (num_iter) 的一维 numpy 数组
      """
      num_instances, num_features = X.shape[0], X.shape[1]
      theta_hist = np.zeros((num_iter + 1, num_features))  # Initialize theta_hist
      theta_hist[0] = theta = np.zeros(num_features)  # Initialize theta
      loss_hist = np.zeros(num_iter)  # Initialize loss_hist
  
      # TODO 2.3.2
  
      for i in range(num_iter):
          if check_gradient:
              assert grad_checker(X, y, theta, lambda_reg), "Gradient check failed!"
          
          grad = compute_regularized_square_loss_gradient(X, y, theta, lambda_reg)
  
          theta = theta - alpha * grad # 更新参数theta
          theta_hist[i + 1] = theta  # 记录参数历史
  
          loss = compute_regularized_square_loss(X, y, theta, lambda_reg)
          loss_hist[i] = loss  # 记录损失历史
  
      return theta_hist, loss_hist
  ```

#### 2.3.3 梯度下降步长选择

<img src="./pic/2_3_3.png" style="zoom:80%;" />

固定正则化系数 $\lambda = 0$ ，取步长 $\alpha \in \{0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1\}$ 。使用全梯度下降，训练步数设置为 1000。目标函数随训练迭代变化的曲线结果如下

![](pic/2_3_3_GD_result.png)

从该结果曲线中可以看出，在步长 $\alpha \in \{0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1\}$ 的范围内

* $\alpha = 0.05$ 时，模型收敛最快
* $\alpha \ge 0.1$ 时，模型会发散


### 2.4 模型选择

#### 2.4.1 K 折划分数据集

<img src="./pic/2_4_1.png" style="zoom:80%;" />

* 在 `sgd/start_code.py` 中函数 `K_fold_split_data` 中实现

  ```python
  def K_fold_split_data(X, y, K=cross_validation_K, shuffle=False, random_seed=None):
      """
      K 折划分数据集
  
      Args：
          X - 特征向量，一个大小为 (num_instances, num_features) 的二维 numpy 数组
          y - 标签向量，一个大小为 (num_instances) 的一维 numpy 数组
          K - 折数
          shuffle - 是否打乱数据集
          random_seed - 随机种子
  
      Return：
          X_train_list - 划分后的训练集特征向量列表
          y_train_list - 划分后的训练集标签向量列表
          X_valid_list - 划分后的验证集特征向量列表
          y_valid_list - 划分后的验证集标签向量列表
      """
      num_instances = X.shape[0]
      if shuffle:
          rng = np.random.RandomState(random_seed)
          indices = rng.permutation(num_instances)
          X = X[indices]
          y = y[indices]
      X_train_list, y_train_list = [], []
      X_valid_list, y_valid_list = [], []
      
      # TODO 2.4.1
      
      # 使用 np.array_split 可以处理 num_instances 不能被 K 整除的情况
      X_folds = np.array_split(X, K)
      y_folds = np.array_split(y, K)
  
      for k in range(K):
          # 第 k 折作为验证集
          X_valid = X_folds[k]
          y_valid = y_folds[k]
          X_valid_list.append(X_valid)
          y_valid_list.append(y_valid)
  
          # 其他 K-1 折合并作为训练集
          X_train_parts = [X_folds[i] for i in range(K) if i != k]
          y_train_parts = [y_folds[i] for i in range(K) if i != k]
          
          # 使用 np.concatenate 将各部分合并成一个数组
          X_train = np.concatenate(X_train_parts, axis=0)
          y_train = np.concatenate(y_train_parts, axis=0)
          
          X_train_list.append(X_train)
          y_train_list.append(y_train)
          
      return X_train_list, y_train_list, X_valid_list, y_valid_list
  ```

#### 2.4.2 K 折交叉验证

<img src="./pic/2_4_2.png" style="zoom:80%;" />

取步长 $\alpha \in \{0.005, 0.01, 0.02, 0.03, 0.04, 0.05\}$ ，正则化系数 $\lambda \in \{ 10^{-7}, 10^{-5}, 10^{-3}, 10^{-1}, 1, 10, 100 \}$ 。使用全梯度下降，训练步数设置为 1000。不同超参数下模型在验证集上的均方误差结果表格如下

| $\alpha$ \ $\lambda$ | $10^{-7}$ | $10^{-5}$ | $10^{-3}$ | $10^{-1}$ | $1$    | $10$   | $100$  |
| :------------------: | :-------- | --------- | --------- | --------- | ------ | ------ | ------ |
|       $0.005$        | 4.0429    | 4.0430    | 4.0508    | 4.7419    | 6.3560 | 6.8222 | 6.8840 |
|        $0.01$        | 3.3282    | 3.3284    | 3.3390    | 4.4478    | 6.3560 | 6.8222 | NaN    |
|        $0.02$        | 3.0342    | 3.0343    | 3.0408    | 4.3824    | 6.3560 | 6.8222 | NaN    |
|        $0.03$        | 2.9874    | 2.9874    | 2.9895    | 4.3794    | 6.3560 | 6.8222 | NaN    |
|        $0.04$        | 2.9792    | 2.9792    | 2.9775    | 4.3792    | 6.3560 | NaN    | NaN    |
|        $0.05$        | 2.9814    | 2.9813    | 2.9763    | 4.3792    | 6.3560 | NaN    | NaN    |

上述结果表格可视化结果如下

<img src="pic/2_4_2_k_fold_cross_validation_3d_bar_chart.png" style="zoom:50%;" />

从以上结果中可以看出

* 正则化系数过大时、步长过大时，会发生梯度爆炸
* 最优超参数为步长 $\alpha = 0.05$ ，正则化系数 $\lambda = 10^{-3}$ 

使用最佳超参数步长 $\alpha = 0.05$ ，正则化系数 $\lambda = 10^{-3}$ ，在完整训练集上重新训练，训练步数设置为 1000。在测试集上的均方误差为 2.407070。

### 2.5 随机梯度下降

<img src="./pic/2_5_0_1.png" style="zoom:80%;" />

<img src="./pic/2_5_0_2.png" style="zoom:80%;" />

#### 2.5.1 $\nabla J_{SGD}(\theta)$ 表达式

<img src="./pic/2_5_1.png" style="zoom:80%;" />

$J_{SGD}(\theta)$ 的矩阵表示形式为
$$
J_{SGD}(\theta) 
&=& \frac{1}{n} \sum_{k=1}^{n} f_{i_k}(\theta) + \lambda\theta^T\theta \\
&=& \frac{1}{n} \sum_{k=1}^{n} (\theta^T x_{i_k} - y_{i_k})^2 + 2\lambda\theta^T\theta
$$
计算梯度 $\nabla J_{SGD}(\theta)$ ，有
$$
\nabla J_{SGD}(\theta) = \frac{2}{n} \sum_{k=1}^{n} (\theta^T x_{i_k} - y_{i_k})x_{i_k} + 2\lambda\theta
$$

#### 2.5.2 随机梯度的无偏性证明

<img src="./pic/2_5_2.png" style="zoom:80%;" />

由 2.2.3 和 2.5.1，有
$$
\nabla_{\theta} J(\theta) 
= \frac{2}{m} X^T (X\theta - y) + 2\lambda\theta \\

\nabla J_{SGD}(\theta) 
= \frac{2}{n} \sum_{k=1}^{n} (\theta^T x_{i_k} - y_{i_k})x_{i_k} + 2\lambda\theta
$$
$\nabla J_{SGD}(\theta)$ 的期望可以表示为 
$$
\mathbb{E}_{i_1, i_2, ..., i_n}[\nabla J_{SGD}(\theta)] 
&=& \mathbb{E}[\frac{2}{n} \sum_{k=1}^{n} (\theta^T x_{i_k} - y_{i_k})x_{i_k} + 2\lambda\theta] \\
&=& \frac{2}{n} \sum_{k=1}^{n} \mathbb{E}[(\theta^T x_{i_k} - y_{i_k})x_{i_k}] + 2\lambda\theta
$$

假设 $i_k$ 从 $\{1, 2, \cdots, m\}$ 中独立同分布采样，且是均匀采样，即 $p(i_k = j) = \frac{1}{m}, \forall j \in \{1, 2, \cdots, m\}$ ，则有
$$
\mathbb{E}\big[(\theta^T x_{i_k} - y_{i_k}) x_{i_k}\big]
= \sum_{j=1}^{m} (\theta^T x_j - y_j)\, x_j\, p(j)
$$
代入，得
$$
\mathbb{E}_{i_1,i_2,...,i_n}[\nabla J_{SGD}(\theta)] 
&=& \frac{2}{n} \sum_{k=1}^{n} \sum_{j=1}^{m}  (\theta^T x_j - y_j) x_j p(j) + 2\lambda\theta \\
&=& \frac{2}{n} \sum_{j=1}^{m} \sum_{k=1}^{n} (\theta^T x_j - y_j) x_j p(j) + 2\lambda\theta \\
&=& \frac{2}{m} \sum_{j=1}^{m} (\theta^T x_j - y_j) x_j + 2\lambda\theta \\
&=& \nabla J(\theta)
$$
即，$\mathbb{E}_{i_1,i_2,...,i_n}[\nabla J_{SGD}(\theta)] = \nabla J(\theta)$ ，得：随机梯度 $\nabla J_{SGD}(\theta)$ 是 $\nabla J(\theta)$ 的无偏估计

#### 2.5.3 SGD算法实现

<img src="./pic/2_5_3.png" style="zoom:80%;" />

* 在 `sgd/start_code.py` 中函数 `stochastic_grad_descent` 中实现

  ```python
  def stochastic_grad_descent(X_train, y_train, X_val, y_val, lambda_reg, alpha=0.1, num_iter=1000, batch_size=1):
      """
      随机梯度下降，并随着训练过程在验证集上验证
  
      参数：
          X_train - 训练集特征向量，数组大小 (num_instances, num_features)
          y_train - 训练集标签向量，数组大小 (num_instances)
          X_val - 验证集特征向量，数组大小 (num_instances, num_features)
          y_val - 验证集标签向量，数组大小 (num_instances)
          alpha - 梯度下降的步长，可自行调整为默认值以外的值
          lambda_reg - 正则化系数，可自行调整为默认值以外的值
          num_iter - 要运行的迭代次数，可自行调整为默认值以外的值
          batch_size - 批大小，可自行调整为默认值以外的值
  
      返回：
          theta_hist - 参数向量的历史，大小的 2D numpy 数组 (num_iter+1, num_features)
          loss hist - 小批量正则化损失函数的历史，数组大小(num_iter)
          validation hist - 验证集上全批量均方误差（不带正则化项）的历史，数组大小(num_iter)
      """
      num_instances, num_features = X_train.shape[0], X_train.shape[1]
      theta_hist = np.zeros((num_iter + 1, num_features))  # Initialize theta_hist
      theta_hist[0] = theta = np.zeros(num_features)  # Initialize theta
      loss_hist = np.zeros(num_iter)  # Initialize loss_hist
      validation_hist = np.zeros(num_iter)  # Initialize validation_hist
  
      # TODO 2.5.3
  
      for i in range(num_iter):
          # 随机选择一个小批量
          replace = batch_size > num_instances
          if replace: # 如果批大小大于训练实例数，则允许重复采样
              print(f"Warning: batch_size ({batch_size}) is greater than number of training instances ({num_instances}). Sampling with replacement.")
          indices = np.random.choice(num_instances, batch_size, replace=replace)
  
          X_batch = X_train[indices]
          y_batch = y_train[indices]
  
          # 计算小批量的梯度
          grad = compute_regularized_square_loss_gradient(X_batch, y_batch, theta, lambda_reg)
  
          # 更新参数theta
          theta = theta - alpha * grad
          theta_hist[i + 1] = theta  # 记录参数历史
  
          # 计算并记录小批量损失
          loss = compute_regularized_square_loss(X_batch, y_batch, theta, lambda_reg)
          loss_hist[i] = loss  # 记录损失历史
  
          # 在验证集上计算并记录均方误差（不带正则化项）
          val_loss = compute_regularized_square_loss(X_val, y_val, theta, lambda_reg=0)
          validation_hist[i] = val_loss  # 记录验证损失历史
  
      return theta_hist, loss_hist, validation_hist
  ```

#### 2.5.4 SGD训练

<img src="./pic/2_5_4.png" style="zoom:80%;" />

固定 $\lambda = 0$ ，取步长 $\eta = 0.05$ ，迭代次数 1000，批大小 $B \in \{1, 4, 8, 16, 32, 64, 128, 256\}$。训练过程中，loss曲线变化如下

<img src="pic/2_5_4_batch_1.png" style="zoom:67%;" />

<img src="pic/2_5_4_batch_4.png" style="zoom:67%;" />

<img src="pic/2_5_4_batch_8.png" style="zoom:67%;" />

<img src="pic/2_5_4_batch_16.png" style="zoom:67%;" />

<img src="pic/2_5_4_batch_32.png" style="zoom:67%;" />

<img src="pic/2_5_4_batch_64.png" style="zoom:67%;" />

<img src="pic/2_5_4_batch_128.png" style="zoom:67%;" />

<img src="pic/2_5_4_batch_256.png" style="zoom:67%;" />

从以上结果可以看出

* $\text{Batch Size}$ 较小时，Loss 一直较大，且波动剧烈，模型不收敛
  * 推断原因为：非常小批量的数据，随机性过大，不能代表整个数据集。模型每次都在极少的数据点上拟合，无法实现在整个数据集上拟合的效果
* 在 $\text{Batch Size} \ge 32$ 时，模型开始收敛

### 2.6 解析解

#### 2.6.1 岭回归解析解

<img src="./pic/2_6_1.png" style="zoom:80%;" />

岭回归目标函数的梯度
$$
\nabla_{\theta} J(\theta) 
= \frac{2}{m} X^T (X\theta - y) + 2\lambda\theta
$$
令 $\nabla_{\theta} J(\theta) = 0$ ，可以得到解析解
$$
\theta^* = \big(X^{T}X + m\lambda I\big)^{-1} X^{T} y
$$
在 `sgd/start_code.py` 中函数 `analytical_solution` 中实现

```python
def analytical_solution(X, y, lambda_reg):
    """
    岭回归解析解

    Args：
        X - 特征向量，一个大小为 (num_instances, num_features) 的二维 numpy 数组
        y - 标签向量，一个大小为 (num_instances) 的一维 numpy 数组
        lambda_reg - 正则化系数

    Return：
        theta - 参数向量
    """
    assert lambda_reg > 0
    # TODO 2.6.1

    num_instances, num_features = X.shape
    identity_matrix = np.identity(num_features)

    # 计算 (X^T X + m * lambda * I)
    term1 = X.T @ X + num_instances * lambda_reg * identity_matrix

    # 计算 X^T y
    term2 = X.T @ y

    # 计算逆并求解 theta
    try:
        term1_inv = np.linalg.inv(term1)
        theta = term1_inv @ term2
    except np.linalg.LinAlgError:
        print("Error: Matrix is singular and cannot be inverted.")
        # 返回零向量
        theta = np.zeros(num_features) 
        
    return theta
```

#### 2.6.2 正则化

<img src="./pic/2_6_2.png" style="zoom:80%;" />

取正则化系数 $\lambda \in \{10^{-9}, 10^{-7}, 10^{-5}, 10^{-3}, 10^{-1}, 0.5, 1, 5, 10, 50, 100\}$ ，求得对应的岭回归模型解析解 $\theta^*$ ，计算解析解在测试集上的均方误差，得到以下表格

| **$\lambda$** | $10^{-9}$ | $10^{-7}$ | $10^{-5}$ | $10^{-3}$ | $10^{-1}$ | $0.5$ | $1$   | $5$   | $10$  | $50$  | $100$ |
| ------------- | --------- | --------- | --------- | --------- | --------- | ----- | ----- | ----- | ----- | ----- | ----- |
| **MSE**       | 2.572     | 2.537     | 2.487     | 2.410     | 2.921     | 3.928 | 4.236 | 4.665 | 4.775 | 4.953 | 4.999 |

从以上结果可以看出，随着正则化系数 $\lambda$ 的增大，解析解在测试集上的 MSE 先减小再增大。

* 正则化系数 $\lambda$ 过小时，岭回归接近于普通的最小二乘线性回归，此时模型可能会过拟合训练数据，模型过于复杂，学习到了数据中的噪声

- 正则化系数 $\lambda$ 合适时，模型在拟合训练数据和控制模型复杂度之间，取得了较好的平衡。适度的正则化惩罚了过大的模型参数，降低了模型对方差（噪声）的敏感度，从而提高了模型在测试集上的泛化能力，使得 MSE 降低
- 正则化系数 $\lambda$ 过大时，对模型参数的惩罚过强，迫使参数 $\theta$ 的值趋近于零，这使得模型过于简单，导致欠拟合
- 总结来说，正则化是避免过拟合的有效手段；正则化系数 $\lambda$ 是一个重要的超参数，需要选择合适的值，其过小或过大都可能导致模型性能下降

#### **2.6.3** 对比梯度下降与解析解

<img src="./pic/2_6_3.png" style="zoom:80%;" />

**理论时间复杂度分析**

* 梯度下降法 GD

  * 计算梯度，更新参数
    $$
    \nabla_{\theta} J(\theta) 
    = \frac{2}{m} X^T (X\theta - y) + 2\lambda\theta \\
    \theta_{t+1} = \theta_t - \eta \nabla_{\theta}J(\theta_t)
    $$

  - 单次迭代复杂度： $O(m(d+1))$

  - 总复杂度： 设需要 $T$ 次迭代才能收敛，总复杂度约为 $O(T m (d+1))$，其中$T$ 的大小依赖于数据、步长选择和收敛标准

* 随机梯度下降法 SGD

  * 计算梯度，更新参数
    $$
    \nabla J_{SGD}(\theta) = \frac{2}{n} \sum_{k=1}^{n} (\theta^T x_{i_k} - y_{i_k})x_{i_k} + 2\lambda\theta \\
    \theta_{t+1} = \theta_t - \eta \nabla J_{SGD}(\theta)
    $$

  * 单词迭代复杂度：$O(n(d+1))$ ，其中 $n$ 为 $\text{Batch Size}$

  * 总复杂度： 设需要 $T'$ 次迭代才能收敛，总复杂度约为 $O(T' n (d+1))$

* 解析解

  * 计算解析解表达式
    $$
    \theta^* = \big(X^{T}X + m\lambda I\big)^{-1} X^{T} y
    $$

  * 复杂度约为 $O(m(d+1)^2 + (d+1)^3)$

**理论对比**

- 梯度下降 GD
  - 优点：避免了直接求逆，对于 $d$ 巨大的情况比解析解更可行；每次迭代成本相对固定
  - 缺点：需要选择合适的步长 $\alpha$ 并进行足够次数的迭代 $T$ 才能收敛，收敛速度可能较慢；需要加载整个数据集计算梯度，当 $m$ 非常大时内存和计算开销大
- 随机梯度下降 SGD
  - 优点：单次迭代计算成本低（只依赖于 batch size $n$），对内存要求低，适合处理超大规模数据集 ($m$ 巨大)；其噪声有时有助于跳出局部最优
  - 缺点：收敛过程有噪声，通常需要更多次迭代才能达到较高精度，对步长选择和衰减策略更敏感；需要仔细调整超参数
- 解析解
  - 优点：一步到位得到精确解，无需选择步长和迭代次数
  - 缺点：计算成本高，特别是当特征维度 $d$ 非常大时，或者当 $m$ 巨大时，消耗时间长、内存占用大；当 $X^TX + m\lambda I$ 接近奇异时可能存在数值稳定性问题

**实验**

取步长 $\alpha = 0.05$ ，正则化系数 $\lambda = 10^{-3}$ ，GD与SGD的训练轮次设置为1000，得到如下结果

|  方法  | 计算时间 (s) | 测试集MSE |
| :----: | ------------ | --------- |
|   GD   | 0.0198       | 2.407070  |
|  SGD   | 0.0584       | 2.308502  |
| 解析解 | 0.0003       | 2.410365  |

绘制出训练过程中，在测试集上的loss曲线

![](pic/2_6_3_result.png)

从以上结果中可以看出，在当前任务（$m=160, d+1=49$）中

* 解析解方法的计算时间优于梯度下降
* 梯度下降方法在对数据的拟合上，优于解析解

## **3 Softmax 回归**

<img src="./pic/3_0.png" style="zoom:80%;" />

### **3.1** 梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{z}}$

<img src="./pic/3_1.png" style="zoom:80%;" />

由
$$
\frac{\partial \mathcal{L}}{\partial z_i}
= -\frac{\partial \log \hat{y}_k}{\partial z_i} 
= -\frac{1}{\hat{y}_k} \frac{\partial \hat{y}_k}{\partial z_i}
$$
当 $i \neq k$ 时，由 $\hat{y}_k = \frac{\exp(z_k)}{\sum_{j=1}^K \exp(z_j)}$ ，得
$$
\frac{\partial \mathcal{L}}{\partial z_i}
&=& -\frac{1}{\hat{y}_k} \frac{\partial \hat{y}_k}{\partial z_i} \\
&=& -\frac{1}{\hat{y}_k} \frac{- \exp(z_k) \cdot \exp(z_i)}{(\sum_{j=1}^K \exp(z_j))^2} \\
&=& \frac{\exp(z_i)}{\sum_{j=1}^K \exp(z_j)} \\
&=& \hat{y}_i
$$
当 $i = k$ 时，有
$$
\frac{\partial \mathcal{L}}{\partial z_k}
&=& -\frac{1}{\hat{y}_k} \frac{\partial \hat{y}_k}{\partial z_k} \\
&=& -\frac{1}{\hat{y}_k} \frac{\exp(z_k) \cdot (\sum_{j=1}^K \exp(z_j) - \exp(z_k))}{(\sum_{j=1}^K \exp(z_j))^2} \\
&=& - \frac{\sum_{j=1}^K \exp(z_j) - \exp(z_k)}{\sum_{j=1}^K \exp(z_j)} \\
&=& \hat{y}_k - 1
$$
综上，有
$$
\frac{\partial \mathcal{L}}{\partial \mathbf{z}} =  \hat{\mathbf{y}} - \mathbf{y}
$$

### 3.2 梯度 $\frac{\partial \mathcal{L}}{\partial \mathbf{W}}, \frac{\partial \mathcal{L}}{\partial \mathbf{b}}$

<img src="./pic/3_2.png" style="zoom:80%;" />

由
$$
\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}
$$
得
$$
\frac{\partial \mathcal{L}}{\partial \mathbf{W}}
= \frac{\partial \mathcal{L}}{\partial \mathbf{z}}\cdot\frac{\partial \mathbf{z}}{\partial \mathbf{W}}
= (\hat{\mathbf{y}} - \mathbf{y})\mathbf{x}^T \\

\frac{\partial \mathcal{L}}{\partial \mathbf{b}}
= \frac{\partial \mathcal{L}}{\partial \mathbf{z}}\cdot\frac{\partial \mathbf{z}}{\partial \mathbf{b}}
= \hat{\mathbf{y}} - \mathbf{y} \\
$$

### **3.3** 海森矩阵 $\mathbf{H}$

<img src="./pic/3_3.png" style="zoom:80%;" />

由 3.1，有
$$
\frac{\partial \mathcal{L}}{\partial z_i} = \hat{y}_i - \mathbf{1}[i=k]
$$
求二阶偏导，有
$$
\frac{\partial^2 \mathcal{L}}{\partial z_j \partial z_i}
=
\begin{cases}
- \dfrac{e^{z_i} e^{z_j}}{\big(\sum_{m=1}^K e^{z_m}\big)^2}
= -\hat{y}_i \hat{y}_j, & j \ne i, \\[8pt]
\dfrac{e^{z_i}\big(\sum_{m=1}^K e^{z_m} - e^{z_i}\big)}{\big(\sum_{m=1}^K e^{z_m}\big)^2}
= \hat{y}_i(1-\hat{y}_i), & j = i.
\end{cases}
$$
得，$\mathcal{L}$ 关于 $\mathbf{z}$ 的海森矩阵
$$
\mathbf{H} 
= \frac{\partial^2 \mathcal{L}}{\partial^2 \mathbf{z}} 
= \operatorname{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}} \hat{\mathbf{y}}^{T}
$$

### **3.4** 海森矩阵 $\mathbf{H}$ 半正定性证明

<img src="./pic/3_4.png" style="zoom:80%;" />

取任意向量 $\mathbf{x} \in R^K$
$$
\mathbf{x}^T \mathbf{H} \mathbf{x}
&=& \mathbf{x}^T \operatorname{diag}(\hat{\mathbf{y}}) \mathbf{x}
- \mathbf{x}^T \hat{\mathbf{y}} \hat{\mathbf{y}}^T \mathbf{x} \\
&=& \sum_{i=1}^n \hat{y}_i x_i^2
- \left(\sum_{i=1}^n \hat{y}_i x_i\right)^2
$$
其中，由柯西-施瓦茨不等式，有
$$
\left(\sum_{i=1}^n \hat{y}_i x_i\right)^2 
\le \left( \sum_{i=1}^n \hat{y}_i \right) \left( \sum_{i=1}^n \hat{y}_i x_i^2 \right)
= \sum_{i=1}^n \hat{y}_i x_i^2
$$
从而，$\forall \mathbf{x} \in R^K$
$$
\mathbf{x}^T \mathbf{H} \mathbf{x}
= \sum_{i=1}^n \hat{y}_i x_i^2
- \left(\sum_{i=1}^n \hat{y}_i x_i\right)^2
\ge 0
$$
即，$\mathbf{H}$ 是半正定的

## **4 支持向量机**

<img src="./pic/4_0.png" style="zoom:80%;" />

### **4.1 硬间隔支持向量机**

<img src="./pic/4_1_0.png" style="zoom:80%;" />

#### **4.1.1** 最大间隔问题与优化问题的等价性

<img src="./pic/4_1_1.png" style="zoom:80%;" />

对于最大间隔问题，希望最大化间隔 $2 \gamma$ ，其中 $\gamma$ 是分类超平面 $w^T x + b = 0$ 到最近样本点的距离

对于线性可分的数据集，硬间隔支持向量机要求完全正确分类，即 $y_i(w^T x_i + b) > 0, \quad 1 \le i \le m$ 

希望所有点到超平面的集合距离都满足 $y_i \frac{w^T x_i + b}{||w||_2} \ge \gamma$ 

由超平面系数的缩放不变性：分类超平面 $w^T x + b = 0$ 对于任意非零常数 $c$ 缩放 $w$ 和 $b$ 得到 $c(w^T x + b) = 0$ 是不变的

可以对 $w$ 和 $b$ 进行缩放，使得在支持向量（离超平面最近的点）上， $|w^T x_i + b| = 1$ 

施加这个缩放后，对于所有点，约束条件变为 $y_i(w^T x_i + b) \ge 1$ 

此时，$\gamma = \frac{y_i(w^T x_i + b)}{||w||_2} = \frac{1}{||w||_2}$

最大化间隔 $2 \gamma$ ，即最大化 $\frac{2}{||w||_2}$ ，等价于最小化  $\frac{1}{2}||w||_2$，等价于最小化  $\frac{1}{2}||w||_2^2$

综上，原问题等价于带约束二次优化问题
$$
\min_{w\in\mathbb{R}^d,\; b\in\mathbb{R}} \; \frac{1}{2}\|w\|_2^2 \\
\quad\text{s.t.}\quad
y_i\big(w^T x_i + b\big)\ge 1, \quad 1 \le i \le m
$$

#### **4.1.2** 硬间隔 SVM 的 KKT 条件

<img src="./pic/4_1_2.png" style="zoom:80%;" />

**原始可行性 Primal feasibility**
$$
y_i(w^T x_i + b) \ge 1, \quad \quad 1 \le i \le m
$$
**对偶可行性 Dual feasibility**
$$
\mu_i \ge 0, \quad \quad 1 \le i \le m
$$
**互补松弛条件 Complementary slackness**
$$
\mu_i (y_i(w^T x_i + b)-1)= 0, \quad \quad 1 \le i \le m
$$
**驻点条件 Stationarity**
$$
\nabla_w L(w,b,\mu)=w-\sum_{i=1}^m \mu_i y_i x_i=0
&\quad \Rightarrow \quad&
w=\sum_{i=1}^m \mu_i y_i x_i \\
\nabla_b L(w,b,\mu)=-\sum_{i=1}^m \mu_i y_i=0
&\quad \Rightarrow \quad&
\sum_{i=1}^m \mu_i y_i=0
$$

#### **4.1.3** 最优解 $w$

<img src="./pic/4_1_3.png" style="zoom:80%;" />

由驻点条件，得
$$
w=\sum_{i=1}^m \alpha_i y_i x_i, \quad \alpha_i = \mu_i \ge 0
$$
由互补松弛条件，得
$$
\alpha_i (y_i(w^T x_i + b)-1)= 0, \quad \quad 1 \le i \le m
$$
当 $\alpha_i \neq 0$ 时，对应的支持向量 $ x_i$ 满足
$$
y_i(w^T x_i + b)-1 = 0
$$
可得，所有支持向量均位于以下分隔边界上
$$
w^T x + b = \pm 1
$$

### **4.2 软间隔支持向量机**

<img src="./pic/4_2_0.png" style="zoom:80%;" />

#### **4.2.1** 拉格朗日函数

<img src="./pic/4_2_1.png" style="zoom:80%;" />

该优化问题的约束条件为
$$
\text{分类间隔约束} \quad 
y_i\big(w^T x_i + b\big)\ge 1-\xi_i \\
\text{松弛变量非负约束} \quad 
\xi_i \ge 0,\quad i=1,\dots,m
$$
引入两组拉格朗日乘子：$\alpha_i \ge 0,\quad \mu_i \ge 0,\quad i=1,\dots,m$

得到拉格朗日函数
$$
L(w,b,\alpha,\xi,\mu)
= \frac{\lambda}{2}\|w\|_2^2 + \frac{1}{m}\sum_{i=1}^m \xi_i^p
+ \sum_{i=1}^m \alpha_i\big((1 - \xi_i) - y_i(w^T x_i + b)\big)
- \sum_{i=1}^m \mu_i \xi_i
$$

#### **4.2.2** 对偶形式

<img src="./pic/4_2_2.png" style="zoom:80%;" />

$p=1$ 时，拉格朗日函数为
$$
L(w,b,\xi,\alpha,\mu)
= \frac{\lambda}{2}\|w\|_2^2 + \frac{1}{m}\sum_{i=1}^m \xi_i
+ \sum_{i=1}^m \alpha_i\big((1 - \xi_i) - y_i(w^T x_i + b)\big)
- \sum_{i=1}^m \mu_i \xi_i \\
\alpha_i \ge 0,\quad \mu_i \ge 0,\quad i=1,\dots,m
$$
对偶目标为
$$
\Gamma(\alpha, \beta) = \inf_{w,b,\xi} L(w,b,\xi,\alpha,\beta)
$$
对 $w$ 求偏导，有
$$
\nabla_w L(w,b,\xi,\alpha,\mu)
= \lambda w - \sum_{i=1}^m \alpha_i y_i x_i=0
\quad \Rightarrow \quad
w= \frac{1}{\lambda} \sum_{i=1}^m \alpha_i y_i x_i
$$
对 $b$ 求偏导，有
$$
\nabla_b L(w,b,\xi,\alpha,\mu)
= -\sum_{i=1}^m \alpha_i y_i = 0
\quad \Rightarrow \quad
\sum_{i=1}^m \alpha_i y_i = 0
$$
对 $\xi_i$ 求偏导，有
$$
\nabla_{\xi_i} L(w,b,\xi,\alpha,\mu)
= \frac{1}{m} - \alpha_i - \mu_i = 0
\quad \Rightarrow \quad
\alpha_i + \mu_i = \frac{1}{m}
$$
将以上式子带入拉格朗日函数表达式，有
$$
\Gamma(\alpha, \beta) = 
\sum_{i=1}^m \alpha_i - \frac{1}{2\lambda} \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j y_i y_j x_i^T x_j
$$

因此，对偶问题为
$$
\max_{\alpha} \left( \sum_{i=1}^m \alpha_i - \frac{1}{2\lambda} \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j y_i y_j x_i^T x_j \right)\\
\text{s.t.} \quad \sum_{i=1}^{m} \alpha_i y_i = 0, \quad 0 \leq \alpha_i \leq \frac{1}{m}, \quad 1 \leq i \leq m
$$


#### **4.2.3** 次梯度下降

<img src="./pic/4_2_3.png" style="zoom:80%;" />

对单样本损失函数
$$
J_i(w,b) = \frac{\lambda}{2}\|w\|^2 + \max\{0, 1 - y_i(w^T x_i + b)\}
$$
当 $y_i(w^T x_i + b) < 1$ 时，可以表示为
$$
J_i(w,b) = \frac{\lambda}{2}\|w\|^2 + 1 - y_i(w^T x_i + b)
$$
此时，有
$$
\frac{\partial J_i}{\partial w} = \lambda w - y_i x_i \\
\frac{\partial J_i}{\partial b} = - y_i
$$
当 $y_i(w^T x_i + b) \ge 1$ 时，可以表示为
$$
J_i(w,b) = \frac{\lambda}{2}\|w\|^2
$$
此时，有
$$
\frac{\partial J_i}{\partial w} = \lambda w \\
\frac{\partial J_i}{\partial b} = 0
$$
综上，单样本损失函数 $J_i(w,b)$ 关于参数 $w$ 和 $b$ 的次梯度可分别表示为
$$
\frac{\partial J_i}{\partial w} &=& 
\begin{cases}
\lambda w - y_i x_i, & \text{若} \; y_i(w^T x_i + b) < 1 \\
\lambda w, & \text{若} \; y_i(w^T x_i + b) \geq 1
\end{cases} \\
\frac{\partial J_i}{\partial b} &=& 
\begin{cases}
-y_i, & \text{若} \; y_i(w^T x_i + b) < 1 \\
0, & \text{若} \; y_i(w^T x_i + b) \geq 1
\end{cases}
$$

### **4.3 核方法**

<img src="./pic/4_3_0.png" style="zoom:80%;" />

#### **4.3.1** 核矩阵半正定性证明

<img src="./pic/4_3_1.png" style="zoom:80%;" />

根据函数 $k(\mathbf{x}_i, \mathbf{x}_j)$ 的定义
$$
k(\mathbf{x}_i, \mathbf{x}_j) = \cos \angle(\mathbf{x}_i, \mathbf{x}_j) = \frac{\mathbf{x}_i \cdot \mathbf{x}_j}{\|\mathbf{x}_i\| \|\mathbf{x}_j\|}
$$
由向量内积的交换律，有
$$
k(\mathbf{x}_i, \mathbf{x}_j) = k(\mathbf{x}_j, \mathbf{x}_i)
$$
从而，由该函数构成的核矩阵 $\mathbf{K} = [k(\mathbf{x}_i, \mathbf{x}_j)]_{i,j}$ 满足
$$
\mathbf{K}_{ij} = \mathbf{K}_{ji}
$$
因此，$\mathbf{K}$ 是对称矩阵



对于任意向量 $\boldsymbol{\alpha} =  (\alpha_1, \alpha_2, \ldots, \alpha_m)^T \in \mathbb{R}^m$
$$
\boldsymbol{\alpha}^T \mathbf{K} \boldsymbol{\alpha} 
&=& \sum_{i=1}^{m} \sum_{j=1}^{m} \alpha_i \alpha_j k(\mathbf{x}_i, \mathbf{x}_j) \\
&=& \sum_{i=1}^{m} \sum_{j=1}^{m} \alpha_i \alpha_j \left( \frac{\mathbf{x}_i \cdot \mathbf{x}_j}{\|\mathbf{x}_i\| \|\mathbf{x}_j\|} \right) \\
&=& \sum_{i=1}^{m} \sum_{j=1}^{m} \left( \alpha_i \frac{\mathbf{x}_i }{\|\mathbf{x}_i\|} \right) \cdot \left( \alpha_j \frac{\mathbf{x}_j }{\|\mathbf{x}_j\|}\right) \\
&=& \left( \sum_{i=1}^{m} \alpha_i \frac{\mathbf{x}_i }{\|\mathbf{x}_i\|} \right) \cdot \left( \sum_{j=1}^{m} \alpha_j \frac{\mathbf{x}_j }{\|\mathbf{x}_j\|}\right) \\
&=& \| \sum_{i=1}^{m} \alpha_i \frac{\mathbf{x}_i }{\|\mathbf{x}_i\|} \|^2 \ge 0
$$
得，$\mathbf{K}$ 是半正定矩阵

综上，由该函数构成的核矩阵 $\mathbf{K} = [k(\mathbf{x}_i, \mathbf{x}_j)]_{i,j}$ 对称半正定



取基函数映射 $\Phi(\mathbf{x})$ 为
$$
\Phi(\mathbf{x}) = \frac{\mathbf{x}}{\|\mathbf{x}\|}
$$

#### **4.3.2** 对偶问题形式

<img src="./pic/4_3_2.png" style="zoom: 55%;" />

上一节的软间隔支持向量机（$p=1$）的对偶问题形式为
$$
\max_{\alpha} \left( \sum_{i=1}^m \alpha_i - \frac{1}{2\lambda} \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j y_i y_j x_i^T x_j \right)\\
\text{s.t.} \quad \sum_{i=1}^{m} \alpha_i y_i = 0, \quad 0 \leq \alpha_i \leq \frac{1}{m}, \quad 1 \leq i \leq m
$$
引入非线性映射 $\Phi$ 和其对应的核函数 $k(\cdot, \cdot)$，转换为
$$
\max_{\alpha} \left( \sum_{i=1}^m \alpha_i - \frac{1}{2\lambda} \sum_{i=1}^m \sum_{j=1}^m \alpha_i \alpha_j y_i y_j k(\mathbf{x}_i, \mathbf{x}_j) \right)\\
\text{s.t.} \quad \sum_{i=1}^{m} \alpha_i y_i = 0, \quad 0 \leq \alpha_i \leq \frac{1}{m}, \quad 1 \leq i \leq m
$$
此时，最优 $w^*$ 满足
$$
w^* = \frac{1}{\lambda} \sum_{i=1}^m \alpha_i y_i \Phi(\mathbf{x}_i)
$$
对于任意测试样本 $\mathbf{x}_{\text{test}}$ ，其分类结果可以表示为
$$
f(\mathbf{x}_{\text{test}}) 
&=& \text{sign}\left( w^{*T} \Phi(\mathbf{x}_\text{test}) + b \right) \\
&=& \text{sign}\left( \left( \frac{1}{\lambda} \sum_{i=1}^m \alpha_i y_i \Phi(\mathbf{x}_i) \right)^T \Phi(\mathbf{x}_\text{test}) + b \right) \\
&=& \text{sign}\left( \frac{1}{\lambda} \sum_{i=1}^{m} \alpha_i y_i \Phi(\mathbf{x}_i)^T \Phi(\mathbf{x}_\text{test}) + b \right) \\
&=& \text{sign}\left( \frac{1}{\lambda} \sum_{i=1}^{m} \alpha_i y_i k(\mathbf{x}_i, \mathbf{x}_{\text{test}}) + b \right)
$$

### **4.4 情绪检测**

<img src="./pic/4_4_0.png" style="zoom:80%;" />

#### **4.4.1** 随机次梯度下降算法实现

<img src="./pic/4_4_1.png" style="zoom:80%;" />

* 在 `svm/start_code.py` 中函数 `linear_svm_subgrad_descent` 中实现

  ```python
  def linear_svm_subgrad_descent(X, y, alpha=0.05, lambda_reg=0.0001, num_iter=60000, batch_size=1):
      """
      线性SVM的随机次梯度下降
  
      参数：
          X - 特征向量，数组大小 (num_instances, num_features)
          y - 标签向量，数组大小 (num_instances)
          alpha - 浮点数。梯度下降步长，可自行调整为默认值以外的值或扩展为步长策略
          lambda_reg - 正则化系数，可自行调整为默认值以外的值
          num_iter - 要运行的迭代次数，可自行调整为默认值以外的值
          batch_size - 批大小，可自行调整为默认值以外的值
  
      返回：
          theta_hist - 参数向量的历史，大小的 2D numpy 数组 (num_iter+1, num_features)
          loss hist - 小批量损失函数的历史，数组大小(num_iter)
      """
      num_instances, num_features = X.shape[0], X.shape[1]
      theta_hist = np.zeros((num_iter + 1, num_features))  # Initialize theta_hist
      theta_hist[0] = theta = np.zeros(num_features)  # Initialize theta
      loss_hist = np.zeros(num_iter)  # Initialize loss_hist
  
      # TODO 4.4.1
      for i in trange(num_iter):
          # 随机选择批次
          batch_indices = np.random.choice(num_instances, size=batch_size, replace=False)
          X_batch = X[batch_indices]
          y_batch = y[batch_indices]
          
          # 计算损失和次梯度
          scores = X_batch.dot(theta)  # 预测分数
          margins = y_batch * scores  # 间隔
          
          # SVM损失：max(0, 1 - y*theta^T*x) + lambda/2 * ||theta||^2
          hinge_loss = np.maximum(0, 1 - margins)
          loss = np.mean(hinge_loss) + lambda_reg * 0.5 * np.dot(theta, theta)
          loss_hist[i] = loss
          
          # 计算次梯度
          subgrad = lambda_reg * theta  # 正则化项的梯度
          
          # 对于每个样本，如果margin < 1，则添加 -y*x 到次梯度
          for j in range(batch_size):
              if margins[j] < 1:
                  subgrad -= y_batch[j] * X_batch[j] / batch_size
          
          # 更新参数
          theta = theta - alpha * subgrad
          theta_hist[i + 1] = theta
      
      return theta_hist, loss_hist
  ```

#### **4.4.2** 超参数调整

<img src="./pic/4_4_2.png" style="zoom:80%;" />

取学习率 $\alpha \in \{0.01, 0.05\}$ ，正则化系数 $\lambda \in \{0.0001, 0.001\}$ ，批大小 $\text{Batch Size} \in \{32, 64\}$

训练过程中的各数据，可视化结果如下

<img src="pic/4_4_2_training_accuracy.png" style="zoom: 25%;" />

<img src="pic/4_4_2_validation_accuracy.png" style="zoom:25%;" />

<img src="pic/4_4_2_training_loss.png" style="zoom:25%;" />

<img src="pic/4_4_2_final_accuracy_comparison.png" style="zoom:25%;" />

在以上参数配置中，最优的参数配置为 $\alpha = 0.05, \quad \lambda = 0.0001, \quad \text{Batch Size} = 32$

学习率 $\alpha$

* 学习率 $\alpha = 0.05$ 时，相比于 $\alpha = 0.01$ 收敛速度更快，且达到了更高的最终验证准确率

正则化参数 $\lambda$

* $\lambda=0.0001$ 的配置获得了更高的验证准确率

- $\lambda=0.001$ 可能造成了过度正则化，限制了模型的学习能力，导致最终性能下降约2-8个百分点

批大小 $\text{Batch Size}$

- 发现小批量更有优势 $\text{Batch Size} = 32$ 的配置在大多数情况下表现优于 $\text{Batch Size} = 64$ ，验证准确率更高且更稳定
- 小批量的梯度噪声可能起到了隐式正则化作用，提高了模型的泛化能力

#### **4.4.3** 核 SVM

<img src="./pic/4_4_3.png" style="zoom:80%;" />

* 在 `svm/start_code.py` 中函数 `kernel_svm_subgrad_descent` 中实现，使用线性核

  ```python
  def kernel_svm_subgrad_descent(X, y, alpha=0.05, lambda_reg=0.0001, num_iter=60000, batch_size=1):
      """
      Kernel SVM的随机次梯度下降
  
      参数：
          X - 特征向量，数组大小 (num_instances, num_features)
          y - 标签向量，数组大小 (num_instances)
          alpha - 浮点数。梯度下降步长，可自行调整为默认值以外的值或扩展为步长策略
          lambda_reg - 正则化系数，可自行调整为默认值以外的值
          num_iter - 要运行的迭代次数，可自行调整为默认值以外的值
          batch_size - 批大小，可自行调整为默认值以外的值
  
      返回：
          theta_hist - 参数向量的历史，大小的 2D numpy 数组 (num_iter+1, num_instances)
          loss hist - 小批量损失函数的历史，数组大小(num_iter)
      """
      num_instances, num_features = X.shape[0], X.shape[1]
      theta_hist = np.zeros((num_iter+1, num_instances))  # Initialize theta_hist
      theta_hist[0] = theta = np.zeros(num_instances)  # Initialize theta
      loss_hist = np.zeros(num_iter)  # Initialize loss_hist
  
      # TODO 4.4.3
      # 预计算核矩阵 K，使用线性核 K(x_i, x_j) = x_i^T * x_j
      K = X.dot(X.T)  # 核矩阵，大小 (num_instances, num_instances)
      
      for i in trange(num_iter):
          # 随机选择批次
          batch_indices = np.random.choice(num_instances, size=batch_size, replace=False)
          y_batch = y[batch_indices]
          
          # 计算预测分数：对于批次中的每个样本 j，分数为 sum_i(theta_i * K(x_i, x_j))
          scores = np.zeros(batch_size)
          for j, batch_idx in enumerate(batch_indices):
              scores[j] = np.sum(theta * K[:, batch_idx])
          
          # 计算间隔
          margins = y_batch * scores
          
          # 计算 Hinge 损失
          hinge_loss = np.maximum(0, 1 - margins)
          
          # 计算总损失：平均 Hinge 损失 + 正则化项
          # 对于核SVM，正则化项是 lambda/2 * theta^T * K * theta
          regularization_loss = lambda_reg * 0.5 * theta.dot(K.dot(theta))
          loss = np.mean(hinge_loss) + regularization_loss
          loss_hist[i] = loss
          
          # 计算次梯度
          # 正则化项的梯度：lambda * K * theta
          subgrad = lambda_reg * K.dot(theta)
          
          # 对于每个批次样本，如果 margin < 1，则添加相应的次梯度
          for j, batch_idx in enumerate(batch_indices):
              if margins[j] < 1:
                  # 对于核SVM，次梯度中每个 theta_k 的贡献是 -y_j * K(x_k, x_j) / batch_size
                  subgrad -= y_batch[j] * K[:, batch_idx] / batch_size
          
          # 更新参数
          theta = theta - alpha * subgrad
          theta_hist[i + 1] = theta
      
      return theta_hist, loss_hist
  ```

尝试参数

```python
alphas = [0.01, 0.05, 0.1]
lambdas = [0.0001, 0.001, 0.01]
batch_sizes = [4, 8, 16, 32, 64]
num_iter = 60000
```

得到最终测试集上的准确率如下，与相同配置的线性SVM进行对比，结果按准确率降序排列

| Method         | $\alpha$ | $\lambda$  | Batch  | Accuracy   | Final Loss   |
| -------------- | -------- | ---------- | ------ | ---------- | ------------ |
| **Linear SVM** | **0.05** | **0.0001** | **16** | **0.8691** | **0.126476** |
| Linear SVM     | 0.05     | 0.0001     | 64     | 0.8670     | 0.114747     |
| Linear SVM     | 0.05     | 0.0001     | 32     | 0.8662     | 0.152652     |
| Linear SVM     | 0.1      | 0.0001     | 8      | 0.8655     | 0.096686     |
| Linear SVM     | 0.1      | 0.0001     | 16     | 0.8648     | 0.096193     |
| Linear SVM     | 0.1      | 0.0001     | 32     | 0.8648     | 0.131593     |
| Linear SVM     | 0.05     | 0.0001     | 8      | 0.8641     | 0.338652     |
| Linear SVM     | 0.1      | 0.0001     | 64     | 0.8633     | 0.133986     |
| Linear SVM     | 0.05     | 0.0001     | 4      | 0.8612     | 0.191816     |
| Linear SVM     | 0.1      | 0.0001     | 4      | 0.8597     | 0.095976     |
| Linear SVM     | 0.1      | 0.001      | 64     | 0.8503     | 0.716376     |
| Linear SVM     | 0.05     | 0.001      | 32     | 0.8489     | 0.593130     |
| Linear SVM     | 0.1      | 0.001      | 16     | 0.8482     | 0.730794     |
| Linear SVM     | 0.05     | 0.001      | 64     | 0.8467     | 0.591900     |
| Linear SVM     | 0.1      | 0.001      | 32     | 0.8460     | 0.546860     |
| Linear SVM     | 0.05     | 0.001      | 4      | 0.8445     | 0.901283     |
| Linear SVM     | 0.05     | 0.001      | 16     | 0.8438     | 0.464843     |
| Linear SVM     | 0.1      | 0.001      | 8      | 0.8438     | 0.607426     |
| Linear SVM     | 0.05     | 0.001      | 8      | 0.8424     | 0.577118     |
| Linear SVM     | 0.1      | 0.001      | 4      | 0.8250     | 0.431254     |
| Linear SVM     | 0.01     | 0.0001     | 16     | 0.8149     | 0.720680     |
| Linear SVM     | 0.01     | 0.0001     | 32     | 0.8149     | 0.571391     |
| Linear SVM     | 0.01     | 0.0001     | 8      | 0.8098     | 0.351899     |
| Linear SVM     | 0.01     | 0.0001     | 64     | 0.8098     | 0.497983     |
| Linear SVM     | 0.01     | 0.0001     | 4      | 0.8084     | 0.571739     |
| Linear SVM     | 0.01     | 0.001      | 16     | 0.8012     | 0.606195     |
| Linear SVM     | 0.01     | 0.001      | 8      | 0.7975     | 0.739508     |
| Linear SVM     | 0.01     | 0.001      | 64     | 0.7932     | 0.630096     |
| Linear SVM     | 0.01     | 0.001      | 32     | 0.7918     | 0.537335     |
| **Kernel SVM** | **0.01** | **0.0001** | **16** | **0.7852** | **4.795204** |
| Linear SVM     | 0.01     | 0.001      | 4      | 0.7838     | 0.885632     |
| Linear SVM     | 0.01     | 0.01       | 8      | 0.7737     | 0.989022     |
| Linear SVM     | 0.05     | 0.01       | 16     | 0.7296     | 0.944785     |
| Kernel SVM     | 0.05     | 0.0001     | 64     | 0.6970     | 37.075523    |
| Kernel SVM     | 0.01     | 0.0001     | 32     | 0.6819     | 8.470912     |
| Linear SVM     | 0.01     | 0.01       | 16     | 0.6602     | 0.912168     |
| Kernel SVM     | 0.01     | 0.001      | 4      | 0.6435     | 9.112387     |
| Kernel SVM     | 0.1      | 0.0001     | 64     | 0.6406     | 70.734721    |
| Linear SVM     | 0.05     | 0.01       | 4      | 0.5965     | 0.976832     |
| Kernel SVM     | 0.01     | 0.0001     | 64     | 0.5539     | 5.307255     |
| Kernel SVM     | 0.05     | 0.0001     | 4      | 0.5365     | 30.250033    |
| Kernel SVM     | 0.01     | 0.001      | 64     | 0.5351     | 3.823934     |
| Kernel SVM     | 0.01     | 0.0001     | 4      | 0.5329     | 2.171994     |
| Linear SVM     | 0.01     | 0.01       | 4      | 0.5170     | 0.746813     |
| Kernel SVM     | 0.01     | 0.001      | 16     | 0.5127     | 8.042440     |
| Kernel SVM     | 0.05     | 0.001      | 16     | 0.5127     | 38.257481    |
| Kernel SVM     | 0.01     | 0.001      | 8      | 0.5112     | 4.312067     |
| Kernel SVM     | 0.01     | 0.01       | 16     | 0.5112     | 5.577467     |
| Kernel SVM     | 0.05     | 0.0001     | 8      | 0.5112     | 5.560262     |
| Kernel SVM     | 0.05     | 0.0001     | 16     | 0.5112     | 21.081367    |
| Kernel SVM     | 0.05     | 0.001      | 8      | 0.5112     | 8.422961     |
| Kernel SVM     | 0.05     | 0.001      | 32     | 0.5112     | 17.220264    |
| Kernel SVM     | 0.05     | 0.01       | 64     | 0.5112     | 371.950789   |
| Kernel SVM     | 0.1      | 0.0001     | 8      | 0.5112     | 39.914535    |
| Kernel SVM     | 0.1      | 0.001      | 8      | 0.5112     | 93.599753    |
| Kernel SVM     | 0.1      | 0.001      | 32     | 0.5112     | 60.020863    |
| Linear SVM     | 0.1      | 0.01       | 16     | 0.5076     | 1.158231     |
| Linear SVM     | 0.05     | 0.01       | 32     | 0.5069     | 0.975233     |
| Kernel SVM     | 0.01     | 0.0001     | 8      | 0.5033     | 4.866456     |
| Linear SVM     | 0.01     | 0.01       | 64     | 0.5018     | 0.920086     |
| Linear SVM     | 0.05     | 0.01       | 8      | 0.4953     | 1.040476     |
| Linear SVM     | 0.01     | 0.01       | 32     | 0.4917     | 0.957022     |
| Linear SVM     | 0.05     | 0.01       | 64     | 0.4895     | 0.915112     |
| Linear SVM     | 0.1      | 0.01       | 4      | 0.4895     | 0.932769     |
| Linear SVM     | 0.1      | 0.01       | 32     | 0.4895     | 0.887603     |
| Kernel SVM     | 0.01     | 0.001      | 32     | 0.4888     | 4.000165     |
| Kernel SVM     | 0.01     | 0.01       | 4      | 0.4888     | 8.070079     |
| Kernel SVM     | 0.01     | 0.01       | 8      | 0.4888     | 6.238523     |
| Kernel SVM     | 0.01     | 0.01       | 32     | 0.4888     | 7.295914     |
| Kernel SVM     | 0.01     | 0.01       | 64     | 0.4888     | 3.277654     |
| Kernel SVM     | 0.05     | 0.0001     | 32     | 0.4888     | 10.622795    |
| Kernel SVM     | 0.05     | 0.001      | 4      | 0.4888     | 20.378089    |
| Kernel SVM     | 0.05     | 0.001      | 64     | 0.4888     | 31.713491    |
| Kernel SVM     | 0.05     | 0.01       | 4      | 0.4888     | 505.159926   |
| Kernel SVM     | 0.05     | 0.01       | 8      | 0.4888     | 338.609068   |
| Kernel SVM     | 0.05     | 0.01       | 16     | 0.4888     | 428.552735   |
| Kernel SVM     | 0.05     | 0.01       | 32     | 0.4888     | 376.076802   |
| Kernel SVM     | 0.1      | 0.0001     | 4      | 0.4888     | 19.430731    |
| Kernel SVM     | 0.1      | 0.0001     | 16     | 0.4888     | 76.859507    |
| Kernel SVM     | 0.1      | 0.0001     | 32     | 0.4888     | 43.761824    |
| Kernel SVM     | 0.1      | 0.001      | 4      | 0.4888     | 65.682210    |
| Kernel SVM     | 0.1      | 0.001      | 16     | 0.4888     | 86.519367    |
| Kernel SVM     | 0.1      | 0.001      | 64     | 0.4888     | 51.986181    |
| Linear SVM     | 0.1      | 0.01       | 8      | 0.4888     | 0.768233     |
| Linear SVM     | 0.1      | 0.01       | 64     | 0.4888     | 1.039834     |
| Kernel SVM     | 0.1      | 0.01       | 4      | 0.0000     | nan          |
| Kernel SVM     | 0.1      | 0.01       | 8      | 0.0000     | nan          |
| Kernel SVM     | 0.1      | 0.01       | 16     | 0.0000     | nan          |
| Kernel SVM     | 0.1      | 0.01       | 32     | 0.0000     | nan          |
| Kernel SVM     | 0.1      | 0.01       | 64     | 0.0000     | nan          |

- Linear SVM 最佳准确率： 86.91%
- Kernel SVM 最佳准确率： 78.52%

从以上结果可以看出，核函数的引入并没有提高当前模型的准确率。

可能原因为，当前数据在高维空间中线性可分，线性模型就能很好地拟合数据，引入核函数后增加了模型的复杂度，容易出现数值不稳定、过拟合的现象

#### **4.4.4** SVM 分类表现

<img src="./pic/4_4_4.png" style="zoom:80%;" />

使用线性 SVM，超参数配置如下

```python
best_alpha = 0.05
best_lambda = 0.0001
best_batch_size = 16
num_iter = 60000
```

得到训练结果

* 准确率 (Accuracy)：0.8655

* F1 值 (F1-Score)：0.8685

* 混淆矩阵 (Confusion Matrix)

    | 实际 \ 预测 | Joy  | Sadness |
    | ----------- | ---- | ------- |
    | Joy         | 614  | 93      |
    | Sadness     | 83   | 583     |


#### **4.4.5** 逻辑斯特回归

<img src="./pic/4_4_5.png" style="zoom:80%;" />

**目标函数**
$$
J(\theta) = \frac{1}{m} \sum_{i=1}^{m} \log(1 + e^{-y_i \theta^T x_i}) + \frac{\lambda}{2} \|\theta\|^2
$$
目标函数的矩阵形式
$$
J(\theta) = \frac{1}{m} \mathbf{1}^T \cdot \log(\mathbf{1} + \exp(-y \odot (X\theta))) + \frac{\lambda}{2} \theta^T \theta
$$
**梯度**
$$
\nabla J(\theta) = \frac{1}{m} \sum_{i=1}^{m} -y_i x_i \sigma(-y_i \theta^T x_i) + \lambda \theta
$$
* 其中 $\sigma(z) = \frac{1}{1+e^{-z}}$ 是 sigmoid 函数

梯度的矩阵形式
$$
\nabla J(\theta) = \frac{1}{m} X^T \left( \sigma(-y \odot (X\theta)) \odot (-y) \right) + \lambda \theta
$$
在 `svm/start_code.py` 中函数 `logistic_regression_gradient_descent` 中实现

```python
def logistic_regression_gradient_descent(X, y, alpha, lambda_reg, num_iter, batch_size):
    """
    逻辑斯特回归的随机梯度下降

    参数：
        X - 特征向量，数组大小 (num_instances, num_features)
        y - 标签向量，数组大小 (num_instances)
        alpha - 浮点数。梯度下降步长，可自行调整为默认值以外的值或扩展为步长策略
        lambda_reg - 正则化系数，可自行调整为默认值以外的值
        num_iter - 要运行的迭代次数，可自行调整为默认值以外的值
        batch_size - 批大小，可自行调整为默认值以外的值
    返回：
        theta_hist - 参数向量的历史，大小的 2D numpy 数组 (num_iter+1, num_features)
        loss hist - 小批量损失函数的历史，数组大小(num_iter)
    """
    num_instances, num_features = X.shape[0], X.shape[1]
    theta_hist = np.zeros((num_iter + 1, num_features))  # Initialize theta_hist
    theta_hist[0] = theta = np.zeros(num_features)  # Initialize theta
    loss_hist = np.zeros(num_iter)  # Initialize loss_hist

    # TODO 4.4.5
    for i in trange(num_iter):
        # 随机选择批次
        batch_indices = np.random.choice(num_instances, size=batch_size, replace=False)
        X_batch = X[batch_indices]
        y_batch = y[batch_indices]
        
        # 计算预测分数
        scores = X_batch.dot(theta)  # theta^T * x_i for each sample
        
        # 计算逻辑回归损失
        # 使用数值稳定的方式计算 log(1 + exp(-y * theta^T * x))
        # 对于每个样本 i: log(1 + exp(-y_i * scores_i))
        margins = y_batch * scores  # y_i * theta^T * x_i
        
        # 数值稳定的损失计算：log(1 + exp(-margins))
        # 当 margins 很大时，exp(-margins) 接近0，log(1 + exp(-margins)) ≈ 0
        # 当 margins 很小时，使用 log(1 + exp(-margins)) = -margins + log(1 + exp(margins))
        loss_per_sample = np.zeros(batch_size)
        for j in range(batch_size):
            if margins[j] > 0:
                loss_per_sample[j] = np.log(1 + np.exp(-margins[j]))
            else:
                loss_per_sample[j] = -margins[j] + np.log(1 + np.exp(margins[j]))
        
        # 总损失：平均逻辑损失 + L2正则化
        logistic_loss = np.mean(loss_per_sample)
        regularization_loss = lambda_reg * 0.5 * np.dot(theta, theta)
        total_loss = logistic_loss + regularization_loss
        loss_hist[i] = total_loss
        
        # 计算梯度
        # 对于逻辑回归，梯度为：-y_i * x_i * sigmoid(-y_i * theta^T * x_i)
        # sigmoid(-z) = 1 / (1 + exp(z))
        
        # 计算 sigmoid(-y_i * theta^T * x_i) for each sample
        sigmoid_values = np.zeros(batch_size)
        for j in range(batch_size):
            # sigmoid(-margins[j]) = 1 / (1 + exp(margins[j]))
            if margins[j] > 0:
                sigmoid_values[j] = np.exp(-margins[j]) / (1 + np.exp(-margins[j]))
            else:
                sigmoid_values[j] = 1 / (1 + np.exp(margins[j]))
        
        # 计算梯度：1/batch_size * sum(-y_i * x_i * sigmoid(-y_i * theta^T * x_i)) + lambda * theta
        gradient = lambda_reg * theta  # 正则化项的梯度
        
        for j in range(batch_size):
            gradient -= y_batch[j] * X_batch[j] * sigmoid_values[j] / batch_size
        
        # 更新参数
        theta = theta - alpha * gradient
        theta_hist[i + 1] = theta
    
    return theta_hist, loss_hist
```

取如下超参数

```python
alphas = [0.05, 0.1]
lambdas = [0.0001, 0.001]
batch_sizes = [16, 32, 64]
num_iter = 60000
```

得到训练结果，如下

| Method | $\alpha$ | $\lambda$ | Batch | Val_Acc | Final_Loss |
|--------|-------|--------|-------|---------|------------|
| Linear SVM | 0.05 | 0.0001 | 16 | 0.8641 | 0.235999 |
| Logistic Reg | 0.05 | 0.0001 | 16 | 0.8438 | 0.433608 |
| Linear SVM | 0.05 | 0.0001 | 32 | 0.8641 | 0.261416 |
| Logistic Reg | 0.05 | 0.0001 | 32 | 0.8482 | 0.428069 |
| Linear SVM | 0.05 | 0.0001 | 64 | **0.8662** | 0.154967 |
| Logistic Reg | 0.05 | 0.0001 | 64 | 0.8460 | 0.415083 |
| Linear SVM | 0.05 | 0.001 | 16 | 0.8460 | 0.507945 |
| Logistic Reg | 0.05 | 0.001 | 16 | 0.8388 | 0.587502 |
| Linear SVM | 0.05 | 0.001 | 32 | 0.8496 | 0.649303 |
| Logistic Reg | 0.05 | 0.001 | 32 | 0.8380 | 0.622054 |
| Linear SVM | 0.05 | 0.001 | 64 | 0.8496 | 0.589780 |
| Logistic Reg | 0.05 | 0.001 | 64 | 0.8366 | 0.602855 |
| Linear SVM | 0.1 | 0.0001 | 16 | 0.8633 | **0.094936** |
| Logistic Reg | 0.1 | 0.0001 | 16 | 0.8583 | 0.291074 |
| Linear SVM | 0.1 | 0.0001 | 32 | 0.8612 | 0.130239 |
| Logistic Reg | 0.1 | 0.0001 | 32 | 0.8568 | 0.378546 |
| Linear SVM | 0.1 | 0.0001 | 64 | 0.8633 | 0.110384 |
| Logistic Reg | 0.1 | 0.0001 | 64 | 0.8583 | 0.396545 |
| Linear SVM | 0.1 | 0.001 | 16 | 0.8532 | 0.514520 |
| Logistic Reg | 0.1 | 0.001 | 16 | 0.8380 | 0.564450 |
| Linear SVM | 0.1 | 0.001 | 32 | 0.8489 | 0.491532 |
| Logistic Reg | 0.1 | 0.001 | 32 | 0.8388 | 0.566088 |
| Linear SVM | 0.1 | 0.001 | 64 | 0.8460 | 0.583580 |
| Logistic Reg | 0.1 | 0.001 | 64 | 0.8395 | 0.601358 |

从以上结果中，可以看出，对于当前任务，Linear SVM 的最终验证集准确率平均比 Logistic Regression 高出约 2-3 个百分点

对于当前任务的TF-IDF特征维度，其维度是22801维，是一种高维稀疏的特征；而 Linear SVM 在高维空间中线性分离效果较好

对于损失函数来说，Hinge Loss (SVM)  对于明确分类边界的任务更有效，Cross-entropy Loss (LR) 提供概率输出，但在此二分类任务中优势不明显

## **5 声明**

* 使用了 Gemini 辅助理解相关概念，使用了 Copilot 辅助代码的编写

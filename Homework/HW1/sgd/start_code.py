import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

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



def grad_checker(X, y, theta, lambda_reg, epsilon=0.01, tolerance=1e-4):
    """梯度检查
    如果实际梯度和近似梯度的欧几里得距离超过容差，则梯度计算不正确。

    Args：
        X - 特征向量，数组大小 (num_instances, num_features)
        y - 标签向量，数组大小 (num_instances)
        theta - 参数向量，数组大小（num_features）
        lambda_reg - 正则化系数
        epsilon - 步长
        tolerance - 容差

    Return：
        梯度是否正确

    """
    grad_computed = compute_regularized_square_loss_gradient(X, y, theta, lambda_reg)
    num_features = theta.shape[0]
    grad_approx = np.zeros(num_features)

    for h in np.identity(num_features):
        J0 = compute_regularized_square_loss(X, y, theta - epsilon * h, lambda_reg)
        J1 = compute_regularized_square_loss(X, y, theta + epsilon * h, lambda_reg)
        grad_approx += (J1 - J0) / (2 * epsilon) * h
    dist = np.linalg.norm(grad_approx - grad_computed)
    return dist <= tolerance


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


cross_validation_K = 5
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



def K_fold_cross_validation(X, y, alphas, lambdas, num_iter=1000, K=cross_validation_K, shuffle=False, random_seed=None):
    """
    K 折交叉验证

    Args：
        X - 特征向量，一个大小为 (num_instances, num_features) 的二维 numpy 数组
        y - 标签向量，一个大小为 (num_instances) 的一维 numpy 数组
        alphas - 搜索的步长列表
        lambdas - 搜索的正则化系数列表
        num_iter - 要运行的迭代次数
        K - 折数
        shuffle - 是否打乱数据集
        random_seed - 随机种子

    Return：
        alpha_best - 最佳步长
        lambda_best - 最佳正则化系数
    """
    alpha_best, lambda_best = None, None
    X_train_list, y_train_list, X_valid_list, y_valid_list = K_fold_split_data(X, y, K, shuffle, random_seed)
    
    # TODO 2.4.2

    min_avg_validation_loss = float('inf')

    print(f"Performing {K}-fold cross-validation...")

    # 遍历所有 alpha 和 lambda 的组合
    for alpha in alphas:
        for lambda_reg in lambdas:
            total_validation_loss = 0
            
            # 在 K 个折上进行训练和验证
            for k in range(K):
                X_train_k, y_train_k = X_train_list[k], y_train_list[k]
                X_valid_k, y_valid_k = X_valid_list[k], y_valid_list[k]

                # 使用全梯度下降进行训练
                theta_hist, _ = grad_descent(X_train_k, y_train_k, lambda_reg, alpha=alpha, num_iter=num_iter)
                
                # 获取最终的 theta
                final_theta = theta_hist[-1]
                
                # 在验证集上计算均方误差（不带正则化项）
                validation_loss = compute_regularized_square_loss(X_valid_k, y_valid_k, final_theta, lambda_reg=0)
                total_validation_loss += validation_loss

            # 计算当前超参数组合的平均验证损失
            avg_validation_loss = total_validation_loss / K if K > 0 else float('inf')
            
            print(f"  Alpha: {alpha}, Lambda: {lambda_reg}, Avg. Validation Loss: {avg_validation_loss:.4f}")

            # 如果找到了更好的超参数组合，则更新
            if avg_validation_loss < min_avg_validation_loss:
                min_avg_validation_loss = avg_validation_loss
                alpha_best = alpha
                lambda_best = lambda_reg

    print(f"\nBest parameters found: Alpha={alpha_best}, Lambda={lambda_best} with avg. validation loss: {min_avg_validation_loss:.4f}")
    return alpha_best, lambda_best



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



def main():
    # 加载数据集
    print('loading the dataset')

    df = pd.read_csv('data.csv', delimiter=',')
    X = df.values[:, :-1]
    y = df.values[:, -1]

    print('Split into Train and Test')
    (X_train, X_test), (y_train, y_test) = split_data(X, y, split_size=[0.8, 0.2], shuffle=True, random_seed=0)

    print("Scaling all to [0, 1]")
    X_train, X_test = feature_normalization(X_train, X_test)
    X_train = np.hstack((X_train, np.ones((X_train.shape[0], 1))))  # 增加偏置项
    X_test = np.hstack((X_test, np.ones((X_test.shape[0], 1))))  # 增加偏置项

    # TODO
    
    print("\nRunning Stochastic Gradient Descent Experiment...")
    # 重新划分训练/验证集
    (X_train_sgd, X_val_sgd), (y_train_sgd, y_val_sgd) = split_data(X_train, y_train, split_size=[0.7, 0.3], shuffle=True, random_seed=2)

    lambda_reg_sgd = 0 # 固定正则化系数
    alpha_sgd = 0.05 # 步长
    num_iter_sgd = 1000 # 迭代次数
    batch_sizes = [1, 4, 8, 16, 32, 64, 128, 256] # 尝试的批大小

    for batch_size in batch_sizes:
        print(f"  Training with batch_size = {batch_size}")

        theta_hist_sgd, loss_hist_sgd, validation_hist_sgd = stochastic_grad_descent(
            X_train_sgd, y_train_sgd, X_val_sgd, y_val_sgd,
            lambda_reg_sgd, alpha_sgd, num_iter_sgd, batch_size
        )

        # 为当前的 batch_size 创建一个新的图形
        plt.figure(figsize=(8, 5)) # 可以调整图形大小

        # 绘制验证集损失曲线 (全批量MSE)
        plt.plot(range(num_iter_sgd), validation_hist_sgd, label='Validation MSE (Full Batch)', color='blue', linewidth=2)

        # 绘制训练集损失曲线 (小批量损失)
        # 为了更好地可视化，可以对小批量损失进行平滑处理，例如使用移动平均
        # 这里我们先直接绘制原始的小批量损失，但它可能会非常震荡
        plt.plot(range(num_iter_sgd), loss_hist_sgd, label='Training Loss (Mini-batch)', color='red', alpha=0.6, linestyle='--')

        plt.xlabel("Iteration")
        plt.ylabel("Loss")
        plt.title(f"SGD Loss vs. Iteration (Batch Size = {batch_size}, alpha={alpha_sgd}, lambda=0)")
        plt.legend()
        plt.grid(True)
        
        # 完全动态的 y 轴上限（使用所有有限值自动计算）
        combined_losses = np.concatenate((validation_hist_sgd, loss_hist_sgd))
        finite_losses = combined_losses[np.isfinite(combined_losses)]
        if finite_losses.size > 0:
            y_min = max(0.0, finite_losses.min() * 0.95)  # 保证下限非负并留一点余量
            y_max = finite_losses.max() * 1.05            # 上限留 5% 余量
            # 如果 y_max 与 y_min 非常接近，扩大范围以便可视化
            if y_max <= y_min:
                y_max = y_min + 1e-6
            plt.ylim(y_min, y_max)
        else:
            # 如果全部为 NaN/Inf，使用默认范围
            plt.ylim(0, 1)

        plt.show() # 在循环内部显示每个 batch_size 的图

        # 安全输出，避免索引异常
        final_val = validation_hist_sgd[-1] if len(validation_hist_sgd) > 0 else float('nan')
        final_train = loss_hist_sgd[-1] if len(loss_hist_sgd) > 0 else float('nan')
        print(f"    Final validation MSE with batch_size = {batch_size}: {final_val:.6f}")
        print(f"    Final training loss (last mini-batch) with batch_size = {batch_size}: {final_train:.6f}")

if __name__ == "__main__":
    main()

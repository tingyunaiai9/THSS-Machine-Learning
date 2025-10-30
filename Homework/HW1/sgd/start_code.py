import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import time # 导入时间模块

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
    
    print("\nComparing Gradient Descent and Analytical Solution...")

    # --- 设定超参数 ---
    alpha_gd = 0.05
    lambda_gd = 1e-3
    lambda_analytical = 1e-3
    num_iter_compare = 1000 # 梯度下降迭代次数

    # --- 1. 批量梯度下降法 (Batch GD) ---
    print("\nRunning Gradient Descent...")
    start_time_gd = time.time()
    # 捕获 theta 历史和 训练损失 历史
    theta_hist_gd_final, loss_hist_train_gd = grad_descent(X_train, y_train, lambda_gd, alpha_gd, num_iter=num_iter_compare)
    theta_gd = theta_hist_gd_final[-1]
    end_time_gd = time.time()
    time_gd = end_time_gd - start_time_gd

    # 计算批量GD在 *测试集* 上的损失历史
    # theta_hist_gd_final 的长度是 num_iter + 1 (包含初始 theta)
    print("  Calculating test loss history for Batch GD...")
    test_loss_hist_gd = [compute_regularized_square_loss(X_test, y_test, theta, lambda_reg=0.0) for theta in theta_hist_gd_final]
    test_mse_gd = test_loss_hist_gd[-1] # 最终的测试 MSE

    print(f"  Gradient Descent completed in {time_gd:.4f} seconds.")
    print(f"  Gradient Descent Test MSE: {test_mse_gd:.6f}")


    # --- 2. 解析解 ---
    print("\nRunning Analytical Solution...")
    if lambda_analytical <= 0:
        print("Error: lambda_reg must be positive for analytical_solution.")
        lambda_analytical = 1e-9
        print(f"Using a small lambda: {lambda_analytical}")
        
    start_time_analytical = time.time()
    theta_analytical = analytical_solution(X_train, y_train, lambda_analytical)
    end_time_analytical = time.time()
    time_analytical = end_time_analytical - start_time_analytical
    # 计算解析解在 *测试集* 上的 MSE
    test_mse_analytical = compute_regularized_square_loss(X_test, y_test, theta_analytical, lambda_reg=0.0)

    print(f"  Analytical Solution completed in {time_analytical:.4f} seconds.")
    print(f"  Analytical Solution Test MSE: {test_mse_analytical:.6f}")


    # --- 3. 随机梯度下降法 (SGD) ---
    print("\nRunning Stochastic Gradient Descent...")
    alpha_sgd_compare = 0.05
    lambda_sgd_compare = lambda_gd
    batch_size_sgd_compare = 128
    num_iter_sgd_compare = 1000 # 保持与 GD 迭代次数一致以便比较
    (X_train_sgd_c, _), (y_train_sgd_c, _) = split_data(X_train, y_train, split_size=[1.0, 0.0]) # 使用全部训练数据

    start_time_sgd = time.time()
    # 捕获 theta 历史, 训练损失 历史, 和 测试损失 历史
    theta_hist_sgd_c, loss_hist_train_sgd, test_loss_hist_sgd = stochastic_grad_descent(
        X_train_sgd_c, y_train_sgd_c, X_test, y_test, # 直接用测试集作为"验证集"
        lambda_sgd_compare, alpha_sgd_compare, num_iter_sgd_compare, batch_size_sgd_compare
    )
    theta_sgd = theta_hist_sgd_c[-1]
    end_time_sgd = time.time()
    time_sgd = end_time_sgd - start_time_sgd

    # test_loss_hist_sgd 的长度是 num_iter。我们需要添加迭代 0 时的损失
    test_loss_0_sgd = compute_regularized_square_loss(X_test, y_test, theta_hist_sgd_c[0], lambda_reg=0.0)
    # 将初始损失添加到数组开头
    test_loss_hist_sgd_full = np.insert(test_loss_hist_sgd, 0, test_loss_0_sgd)
    test_mse_sgd = test_loss_hist_sgd_full[-1]

    print(f"  Stochastic Gradient Descent completed in {time_sgd:.4f} seconds.")
    print(f"  Stochastic Gradient Descent Test MSE: {test_mse_sgd:.6f}")


    # --- 4. 绘图对比 ---
    print("\nPlotting comparison graph...")
    plt.figure(figsize=(12, 7))

    # 绘制 Batch GD 的测试损失曲线 (长度 num_iter + 1)
    plt.plot(range(num_iter_compare + 1), test_loss_hist_gd, label='Batch GD (Test Loss)', color='blue', linewidth=2)

    # 绘制 SGD 的测试损失曲线 (长度 num_iter + 1)
    plt.plot(range(num_iter_sgd_compare + 1), test_loss_hist_sgd_full, label=f'SGD (Test Loss, batch_size={batch_size_sgd_compare})', color='red', linestyle='--', alpha=0.8)

    # 绘制解析解的测试 MSE 水平线
    plt.axhline(y=test_mse_analytical, color='green', linestyle=':', linewidth=2, label=f'Analytical Solution (Test MSE = {test_mse_analytical:.6f})')

    plt.xlabel("Iteration")
    plt.ylabel("Test MSE (Full Batch)")
    plt.title("Comparison of Optimization Methods on Test Set (lambda=1e-3)")
    plt.legend()
    plt.grid(True)

    # 设定 Y 轴范围，以便更好地观察收敛
    all_losses = np.concatenate((test_loss_hist_gd, test_loss_hist_sgd_full, [test_mse_analytical]))
    finite_losses = all_losses[np.isfinite(all_losses)]
    if finite_losses.size > 0:
        y_min = max(0.0, finite_losses.min() * 0.95)
        y_max = min(finite_losses.max() * 1.05, np.percentile(finite_losses, 99) * 2) # 避免早期极端值拉高 Y 轴
        if y_max <= y_min:
            y_max = y_min + 1e-6
        plt.ylim(y_min, y_max)
    else:
        plt.ylim(0, 1) # 默认

    plt.show()


    # --- 结果分析 (写入 Markdown) ---
    print(f"\nDataset dimensions: m (samples) = {X_train.shape[0]}, d+1 (features) = {X_train.shape[1]}")




if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import trange
import os
from datetime import datetime


def load_text_dataset(filename, positive='joy', negative='sadness'):
    """
    从文件filename读入文本数据集
    """
    data = pd.read_csv(filename)
    is_positive = data.Emotion == positive
    is_negative = data.Emotion == negative
    data = data[is_positive | is_negative]
    X = data.Text  # 输入文本
    y = np.array(data.Emotion == positive) * 2 - 1  # 1: positive, -1: negative
    return X, y


def vectorize(train, val):
    """
    将训练集和验证集中的文本转成向量表示

    Args：
        train - 训练集，大小为 num_instances 的文本数组
        val - 测试集，大小为 num_instances 的文本数组
    Return：
        train_normalized - 向量化的训练集 (num_instances, num_features)
        val_normalized - 向量化的测试集 (num_instances, num_features)
    """
    tfidf = TfidfVectorizer(stop_words='english', use_idf=True, smooth_idf=True, sublinear_tf=True, ngram_range=(1,2))
    train_normalized = tfidf.fit_transform(train).toarray()
    val_normalized = tfidf.transform(val).toarray()
    return train_normalized, val_normalized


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


def main():
    # 加载所有数据
    X_train, y_train = load_text_dataset("data_train.csv", "joy", "sadness")
    X_val, y_val = load_text_dataset("data_val.csv")
    print("Training Set Size: {} Validation Set Size: {}".format(len(X_train), len(X_val)))

    # 将训练集和验证集中的文本转成向量表示
    X_train_vect, X_val_vect = vectorize(X_train, X_val)
    X_train_vect = np.hstack((X_train_vect, np.ones((X_train_vect.shape[0], 1))))  # 增加偏置项
    X_val_vect = np.hstack((X_val_vect, np.ones((X_val_vect.shape[0], 1))))  # 增加偏置项

    # 网格搜索参数
    alphas = [0.05, 0.1]
    lambdas = [0.0001, 0.001]
    batch_sizes = [16, 32, 64]
    num_iter = 60000
    
    # 创建结果文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"comparison_results_{timestamp}.txt"
    
    print("\n" + "="*80)
    print("网格搜索: Linear SVM vs Logistic Regression")
    print("="*80)
    print(f"参数组合: {len(alphas)} α × {len(lambdas)} λ × {len(batch_sizes)} batch = {len(alphas) * len(lambdas) * len(batch_sizes)} 组合")
    print(f"每组合训练2个模型 (SVM + LR)，共 {len(alphas) * len(lambdas) * len(batch_sizes) * 2} 个模型")
    
    # 初始化结果文件
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("Linear SVM vs Logistic Regression Comparison\n")
        f.write("="*80 + "\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Dataset: Joy vs Sadness, Train: {len(X_train)}, Val: {len(X_val)}\n")
        f.write(f"Iterations: {num_iter}\n\n")
        f.write(f"{'Method':<15} {'Alpha':<8} {'Lambda':<10} {'Batch':<8} {'Val_Acc':<10} {'Final_Loss':<12}\n")
        f.write("-"*80 + "\n")
    
    experiment_count = 0
    total_experiments = len(alphas) * len(lambdas) * len(batch_sizes) * 2
    
    # 网格搜索
    for alpha in alphas:
        for lambda_reg in lambdas:
            for batch_size in batch_sizes:
                
                # 训练 Linear SVM
                experiment_count += 1
                print(f"\n[{experiment_count}/{total_experiments}] Linear SVM: α={alpha}, λ={lambda_reg}, batch={batch_size}")
                
                svm_theta_hist, svm_loss_hist = linear_svm_subgrad_descent(
                    X_train_vect, y_train, alpha=alpha, lambda_reg=lambda_reg, 
                    num_iter=num_iter, batch_size=batch_size
                )
                
                # SVM预测
                svm_val_scores = X_val_vect.dot(svm_theta_hist[-1])
                svm_val_preds = np.sign(svm_val_scores)
                svm_val_preds[svm_val_preds == 0] = 1
                svm_accuracy = np.mean(svm_val_preds == y_val)
                
                print(f"SVM 验证准确率: {svm_accuracy:.4f}, 最终损失: {svm_loss_hist[-1]:.6f}")
                
                # 记录SVM结果
                with open(results_file, 'a', encoding='utf-8') as f:
                    f.write(f"{'Linear SVM':<15} {alpha:<8} {lambda_reg:<10} {batch_size:<8} {svm_accuracy:<10.4f} {svm_loss_hist[-1]:<12.6f}\n")
                
                # 训练 Logistic Regression
                experiment_count += 1
                print(f"[{experiment_count}/{total_experiments}] Logistic Reg: α={alpha}, λ={lambda_reg}, batch={batch_size}")
                
                lr_theta_hist, lr_loss_hist = logistic_regression_gradient_descent(
                    X_train_vect, y_train, alpha=alpha, lambda_reg=lambda_reg,
                    num_iter=num_iter, batch_size=batch_size
                )
                
                # LR预测
                lr_val_scores = X_val_vect.dot(lr_theta_hist[-1])
                lr_val_probs = 1 / (1 + np.exp(-lr_val_scores))
                lr_val_preds = np.where(lr_val_probs > 0.5, 1, -1)
                lr_accuracy = np.mean(lr_val_preds == y_val)
                
                print(f"LR  验证准确率: {lr_accuracy:.4f}, 最终损失: {lr_loss_hist[-1]:.6f}")
                
                # 记录LR结果
                with open(results_file, 'a', encoding='utf-8') as f:
                    f.write(f"{'Logistic Reg':<15} {alpha:<8} {lambda_reg:<10} {batch_size:<8} {lr_accuracy:<10.4f} {lr_loss_hist[-1]:<12.6f}\n")
    
    print("\n" + "="*80)
    print("网格搜索完成!")
    print(f"结果已保存到: {results_file}")
    print("="*80)


if __name__ == '__main__':
    main()

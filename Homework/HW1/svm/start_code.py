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

    # TODO 4.5.5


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
    alphas = [0.01, 0.05, 0.1]
    lambdas = [0.0001, 0.001, 0.01]
    batch_sizes = [4, 8, 16, 32, 64]
    num_iter = 60000  # 固定迭代次数
    
    print("Starting Grid Search...")
    print(f"Alpha values: {alphas}")
    print(f"Lambda values: {lambdas}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Iterations: {num_iter}")
    print("="*80)
    
    # 存储结果
    results = []
    
    # 网格搜索
    total_experiments = len(alphas) * len(lambdas) * len(batch_sizes) * 2  # 2种SVM
    current_experiment = 0
    
    for alpha in alphas:
        for lambda_reg in lambdas:
            for batch_size in batch_sizes:
                current_experiment += 1
                
                print(f"\nExperiment {current_experiment}/{total_experiments//2} (Linear SVM)")
                print(f"Hyperparameters: α={alpha}, λ={lambda_reg}, batch={batch_size}")
                print("-" * 50)
                
                # 训练线性SVM
                print("Training Linear SVM...")
                linear_theta_hist, linear_loss_hist = linear_svm_subgrad_descent(
                    X_train_vect, y_train,
                    alpha=alpha,
                    lambda_reg=lambda_reg,
                    num_iter=num_iter,
                    batch_size=batch_size
                )
                
                # 线性SVM预测
                linear_final_theta = linear_theta_hist[-1]
                linear_val_scores = X_val_vect.dot(linear_final_theta)
                linear_val_predictions = np.sign(linear_val_scores)
                linear_val_predictions[linear_val_predictions == 0] = 1
                
                linear_val_acc = np.mean(linear_val_predictions == y_val)
                
                print(f"Linear SVM Validation Accuracy: {linear_val_acc:.4f}")
                
                # 存储线性SVM结果
                results.append({
                    'method': 'Linear SVM',
                    'alpha': alpha,
                    'lambda_reg': lambda_reg,
                    'batch_size': batch_size,
                    'val_accuracy': linear_val_acc,
                    'final_loss': linear_loss_hist[-1]
                })
                
                # 训练核SVM
                current_experiment += 1
                print(f"\nExperiment {current_experiment}/{total_experiments//2} (Kernel SVM)")
                print(f"Hyperparameters: α={alpha}, λ={lambda_reg}, batch={batch_size}")
                print("-" * 50)
                
                print("Training Kernel SVM...")
                kernel_theta_hist, kernel_loss_hist = kernel_svm_subgrad_descent(
                    X_train_vect, y_train,
                    alpha=alpha,
                    lambda_reg=lambda_reg,
                    num_iter=num_iter,
                    batch_size=batch_size
                )
                
                # 核SVM预测函数
                def kernel_svm_predict(X_test, X_train, theta):
                    """使用训练好的核SVM模型进行预测"""
                    K_test = X_test.dot(X_train.T)
                    scores = K_test.dot(theta)
                    predictions = np.sign(scores)
                    predictions[predictions == 0] = 1
                    return predictions, scores
                
                # 核SVM预测
                kernel_final_theta = kernel_theta_hist[-1]
                kernel_val_predictions, kernel_val_scores = kernel_svm_predict(X_val_vect, X_train_vect, kernel_final_theta)
                
                kernel_val_acc = np.mean(kernel_val_predictions == y_val)
                
                print(f"Kernel SVM Validation Accuracy: {kernel_val_acc:.4f}")
                
                # 存储核SVM结果
                results.append({
                    'method': 'Kernel SVM',
                    'alpha': alpha,
                    'lambda_reg': lambda_reg,
                    'batch_size': batch_size,
                    'val_accuracy': kernel_val_acc,
                    'final_loss': kernel_loss_hist[-1]
                })
    
    # 保存结果到文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = f"grid_search_results_{timestamp}.txt"
    
    with open(results_file, 'w', encoding='utf-8') as f:
        f.write("SVM Grid Search Results\n")
        f.write("="*80 + "\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("Dataset: Joy vs Sadness emotion classification\n")
        f.write(f"Training Size: {len(X_train)}, Validation Size: {len(X_val)}\n")
        f.write(f"Feature Dimension: {X_train_vect.shape[1]}\n")
        f.write(f"Iterations: {num_iter}\n\n")
        
        f.write("Grid Search Parameters:\n")
        f.write(f"Alpha: {alphas}\n")
        f.write(f"Lambda: {lambdas}\n")
        f.write(f"Batch Size: {batch_sizes}\n\n")
        
        f.write("Detailed Results:\n")
        f.write("-"*80 + "\n")
        f.write(f"{'Method':<12} {'Alpha':<8} {'Lambda':<10} {'Batch':<8} {'Val Acc':<10} {'Final Loss':<12}\n")
        f.write("-"*80 + "\n")
        
        # 按验证准确率降序排序
        results_sorted = sorted(results, key=lambda x: x['val_accuracy'], reverse=True)
        
        for result in results_sorted:
            f.write(f"{result['method']:<12} {result['alpha']:<8} {result['lambda_reg']:<10} "
                   f"{result['batch_size']:<8} {result['val_accuracy']:<10.4f} {result['final_loss']:<12.6f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("Best Results Summary:\n")
        f.write("="*80 + "\n")
        
        # 找到最佳结果
        best_overall = results_sorted[0]
        best_linear = next(r for r in results_sorted if r['method'] == 'Linear SVM')
        best_kernel = next(r for r in results_sorted if r['method'] == 'Kernel SVM')
        
        f.write("\nBest Overall:\n")
        f.write(f"Method: {best_overall['method']}\n")
        f.write(f"Hyperparameters: α={best_overall['alpha']}, λ={best_overall['lambda_reg']}, batch={best_overall['batch_size']}\n")
        f.write(f"Validation Accuracy: {best_overall['val_accuracy']:.4f}\n")
        f.write(f"Final Loss: {best_overall['final_loss']:.6f}\n")
        
        f.write("\nBest Linear SVM:\n")
        f.write(f"Hyperparameters: α={best_linear['alpha']}, λ={best_linear['lambda_reg']}, batch={best_linear['batch_size']}\n")
        f.write(f"Validation Accuracy: {best_linear['val_accuracy']:.4f}\n")
        f.write(f"Final Loss: {best_linear['final_loss']:.6f}\n")
        
        f.write("\nBest Kernel SVM:\n")
        f.write(f"Hyperparameters: α={best_kernel['alpha']}, λ={best_kernel['lambda_reg']}, batch={best_kernel['batch_size']}\n")
        f.write(f"Validation Accuracy: {best_kernel['val_accuracy']:.4f}\n")
        f.write(f"Final Loss: {best_kernel['final_loss']:.6f}\n")
        
        f.write("\nMethod Comparison:\n")
        f.write(f"Linear SVM Best:  {best_linear['val_accuracy']:.4f}\n")
        f.write(f"Kernel SVM Best:  {best_kernel['val_accuracy']:.4f}\n")
        f.write(f"Improvement:      {best_kernel['val_accuracy'] - best_linear['val_accuracy']:+.4f}\n")
    
    print("\n" + "="*80)
    print("GRID SEARCH COMPLETED!")
    print("="*80)
    print(f"Results saved to: {results_file}")
    print("\nBest Overall Result:")
    print(f"Method: {best_overall['method']}")
    print(f"Hyperparameters: α={best_overall['alpha']}, λ={best_overall['lambda_reg']}, batch={best_overall['batch_size']}")
    print(f"Validation Accuracy: {best_overall['val_accuracy']:.4f}")
    print("="*80)

    # 逻辑斯特回归的随机梯度下降训练
    # TODO


if __name__ == '__main__':
    main()

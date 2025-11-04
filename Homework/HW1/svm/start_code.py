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

    # 使用最佳配置训练Linear SVM
    print("\n" + "="*60)
    print("训练 Linear SVM 模型 (最佳配置)")
    print("="*60)
    print("超参数配置: α=0.05, λ=0.0001, batch_size=16")
    
    # 最佳超参数
    best_alpha = 0.05
    best_lambda = 0.0001
    best_batch_size = 16
    num_iter = 60000
    
    # 训练模型
    print("开始训练...")
    theta_hist, loss_hist = linear_svm_subgrad_descent(
        X_train_vect, y_train,
        alpha=best_alpha,
        lambda_reg=best_lambda,
        num_iter=num_iter,
        batch_size=best_batch_size
    )
    
    # 获取最终模型参数
    final_theta = theta_hist[-1]
    
    # 在验证集上进行预测
    val_scores = X_val_vect.dot(final_theta)
    val_predictions = np.sign(val_scores)
    val_predictions[val_predictions == 0] = 1  # 处理得分为0的情况
    
    # 计算性能指标
    print("\n" + "="*60)
    print("模型在验证集上的分类表现")
    print("="*60)
    
    # 1. 准确率 (Accuracy)
    accuracy = np.mean(val_predictions == y_val)
    print(f"准确率 (Accuracy): {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 2. 计算混淆矩阵
    # 将标签转换为0,1便于计算 (1->1, -1->0)
    y_val_binary = (y_val + 1) // 2  # joy: 1->1, sadness: -1->0
    pred_binary = (val_predictions + 1) // 2  # joy: 1->1, sadness: -1->0
    
    # 混淆矩阵计算
    tp = np.sum((y_val_binary == 1) & (pred_binary == 1))  # True Positive (正确预测为joy)
    tn = np.sum((y_val_binary == 0) & (pred_binary == 0))  # True Negative (正确预测为sadness)
    fp = np.sum((y_val_binary == 0) & (pred_binary == 1))  # False Positive (错误预测为joy)
    fn = np.sum((y_val_binary == 1) & (pred_binary == 0))  # False Negative (错误预测为sadness)
    
    print("\n混淆矩阵 (Confusion Matrix):")
    print("               预测")
    print("实际    Joy    Sadness")
    print(f"Joy     {tp:<6} {fn:<6}")
    print(f"Sadness {fp:<6} {tn:<6}")
    
    # 3. 计算精确率、召回率和F1值
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    print("\n详细性能指标:")
    print(f"精确率 (Precision): {precision:.4f}")
    print(f"召回率 (Recall): {recall:.4f}")
    print(f"F1 值 (F1-Score): {f1_score:.4f}")
    
    # 4. 额外信息
    print("\n额外信息:")
    print(f"总样本数: {len(y_val)}")
    print(f"Joy 样本数: {np.sum(y_val == 1)}")
    print(f"Sadness 样本数: {np.sum(y_val == -1)}")
    print(f"最终训练损失: {loss_hist[-1]:.6f}")
    
    print("="*60)

    # 逻辑斯特回归的随机梯度下降训练
    # TODO


if __name__ == '__main__':
    main()

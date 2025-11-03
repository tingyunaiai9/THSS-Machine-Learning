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

    # TODO 4.5.3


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
    print("Training Set Text:", X_train, sep='\n')

    # 将训练集和验证集中的文本转成向量表示
    X_train_vect, X_val_vect = vectorize(X_train, X_val)
    X_train_vect = np.hstack((X_train_vect, np.ones((X_train_vect.shape[0], 1))))  # 增加偏置项
    X_val_vect = np.hstack((X_val_vect, np.ones((X_val_vect.shape[0], 1))))  # 增加偏置项

    # SVM的随机次梯度下降训练
    # TODO 4.4.2
    print("\nStarting SVM Training with Accuracy Tracking...")

    # 创建输出目录
    output_dir = "svm_results"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 定义SVM超参数 - 方便调整和保存
    svm_hyperparams = {
        'alpha': 0.05,           # 学习率
        'lambda_reg': 0.001,    # 正则化系数
        'num_iter': 60000,       # 迭代次数
        'batch_size': 64,        # 批大小
        'positive_class': 'joy', # 正类标签
        'negative_class': 'sadness' # 负类标签
    }
    
    # 训练过程中的评估间隔（每多少次迭代评估一次）
    eval_interval = 1000  # 可调整
    
    print(f"Training with evaluation every {eval_interval} iterations...")
    
    # 修改SVM训练函数以支持训练过程中的准确率计算
    def linear_svm_with_accuracy_tracking(X_train, y_train, X_val, y_val, alpha=0.05, lambda_reg=0.0001, 
                                        num_iter=60000, batch_size=1, eval_interval=1000):
        """
        带准确率跟踪的线性SVM训练
        """
        num_instances, num_features = X_train.shape[0], X_train.shape[1]
        theta_hist = np.zeros((num_iter + 1, num_features))
        theta_hist[0] = theta = np.zeros(num_features)
        loss_hist = np.zeros(num_iter)
        
        # 存储准确率历史
        train_acc_hist = []
        val_acc_hist = []
        eval_iterations = []
        
        def calculate_accuracy(X, y, theta):
            """计算准确率"""
            scores = X.dot(theta)
            predictions = np.sign(scores)
            predictions[predictions == 0] = 1  # 处理边界情况
            accuracy = np.mean(predictions == y)
            return accuracy
        
        # 初始准确率
        train_acc = calculate_accuracy(X_train, y_train, theta)
        val_acc = calculate_accuracy(X_val, y_val, theta)
        train_acc_hist.append(train_acc)
        val_acc_hist.append(val_acc)
        eval_iterations.append(0)
        
        print(f"Initial - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
        
        for i in trange(num_iter):
            # 随机选择批次
            batch_indices = np.random.choice(num_instances, size=batch_size, replace=False)
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]
            
            # 计算损失和次梯度
            scores = X_batch.dot(theta)
            margins = y_batch * scores
            
            # SVM损失
            hinge_loss = np.maximum(0, 1 - margins)
            loss = np.mean(hinge_loss) + lambda_reg * 0.5 * np.dot(theta, theta)
            loss_hist[i] = loss
            
            # 计算次梯度
            subgrad = lambda_reg * theta
            
            for j in range(batch_size):
                if margins[j] < 1:
                    subgrad -= y_batch[j] * X_batch[j] / batch_size
            
            # 更新参数
            theta = theta - alpha * subgrad
            theta_hist[i + 1] = theta
            
            # 定期评估准确率
            if (i + 1) % eval_interval == 0:
                train_acc = calculate_accuracy(X_train, y_train, theta)
                val_acc = calculate_accuracy(X_val, y_val, theta)
                train_acc_hist.append(train_acc)
                val_acc_hist.append(val_acc)
                eval_iterations.append(i + 1)
                
                print(f"Iter {i+1:6d} - Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}, Loss: {loss:.6f}")
        
        return theta_hist, loss_hist, train_acc_hist, val_acc_hist, eval_iterations
    
    # 训练SVM并跟踪准确率
    theta_hist, loss_hist, train_acc_hist, val_acc_hist, eval_iterations = linear_svm_with_accuracy_tracking(
        X_train_vect, y_train, X_val_vect, y_val,
        alpha=svm_hyperparams['alpha'], 
        lambda_reg=svm_hyperparams['lambda_reg'], 
        num_iter=svm_hyperparams['num_iter'], 
        batch_size=svm_hyperparams['batch_size'],
        eval_interval=eval_interval
    )
    
    print(f"SVM training completed.")
    
    # 保存准确率历史
    accuracy_file = os.path.join(output_dir, f"svm_accuracy_history_{timestamp}.csv")
    with open(accuracy_file, 'w') as f:
        f.write("iteration,train_accuracy,val_accuracy\n")
        for i, (iter_num, train_acc, val_acc) in enumerate(zip(eval_iterations, train_acc_hist, val_acc_hist)):
            f.write(f"{iter_num},{train_acc:.6f},{val_acc:.6f}\n")
    
    print(f"Accuracy history saved to {accuracy_file}")
    
    # 保存损失历史
    loss_file = os.path.join(output_dir, f"svm_loss_history_{timestamp}.csv")
    with open(loss_file, 'w') as f:
        f.write("iteration,loss\n")
        for i, loss in enumerate(loss_hist):
            f.write(f"{i},{loss:.6f}\n")
    
    print(f"Loss history saved to {loss_file}")
    
    # 获取最终模型参数
    final_theta = theta_hist[-1]

    # 计算SVM模型在验证集上的准确率，F1-Score以及混淆矩阵
    # TODO
    print("\nFinal Evaluation...")
    
    # 最终预测
    train_scores = X_train_vect.dot(final_theta)
    train_predictions = np.sign(train_scores)
    train_predictions[train_predictions == 0] = 1
    
    val_scores = X_val_vect.dot(final_theta)
    val_predictions = np.sign(val_scores)
    val_predictions[val_predictions == 0] = 1
    
    # 计算最终准确率
    final_train_acc = np.mean(train_predictions == y_train)
    final_val_acc = np.mean(val_predictions == y_val)
    
    print(f"Final Train Accuracy: {final_train_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")
    
    # 保存训练结果摘要
    summary_file = os.path.join(output_dir, f"svm_training_summary_{timestamp}.txt")
    with open(summary_file, 'w', encoding='utf-8') as f:
        f.write("SVM Training Summary\n")
        f.write("="*50 + "\n")
        f.write(f"Experiment ID: {timestamp}\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("Training Configuration:\n")
        f.write("-" * 30 + "\n")
        for key, value in svm_hyperparams.items():
            f.write(f"{key:12}: {value}\n")
        f.write(f"eval_interval: {eval_interval}\n\n")
        
        f.write("Dataset Information:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Training Set Size: {len(X_train)}\n")
        f.write(f"Validation Set Size: {len(X_val)}\n")
        f.write(f"Feature Dimension: {X_train_vect.shape[1]}\n\n")
        
        f.write("Training Results:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Initial Train Accuracy: {train_acc_hist[0]:.6f}\n")
        f.write(f"Initial Val Accuracy:   {val_acc_hist[0]:.6f}\n")
        f.write(f"Final Train Accuracy:   {final_train_acc:.6f}\n")
        f.write(f"Final Val Accuracy:     {final_val_acc:.6f}\n\n")
        
        f.write(f"Best Train Accuracy:    {max(train_acc_hist):.6f}\n")
        f.write(f"Best Val Accuracy:      {max(val_acc_hist):.6f}\n\n")
        
        f.write("Loss Statistics:\n")
        f.write("-" * 30 + "\n")
        f.write(f"Initial Loss: {loss_hist[0]:.6f}\n")
        f.write(f"Final Loss:   {loss_hist[-1]:.6f}\n")
        f.write(f"Min Loss:     {np.min(loss_hist):.6f}\n")
        
        # 计算准确率改进
        train_improvement = final_train_acc - train_acc_hist[0]
        val_improvement = final_val_acc - val_acc_hist[0]
        f.write(f"\nAccuracy Improvement:\n")
        f.write(f"Train: {train_improvement:+.6f}\n")
        f.write(f"Val:   {val_improvement:+.6f}\n")
        
        f.write(f"\nFiles Generated:\n")
        f.write(f"• Accuracy History: svm_accuracy_history_{timestamp}.csv\n")
        f.write(f"• Loss History: svm_loss_history_{timestamp}.csv\n")
        f.write(f"• Training Summary: svm_training_summary_{timestamp}.txt\n")
    
    print(f"Training summary saved to {summary_file}")
    
    # 可选：创建简单的可视化文本报告
    try:
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # 绘制准确率曲线
        ax1.plot(eval_iterations, train_acc_hist, 'b-', label='Train Accuracy', linewidth=2)
        ax1.plot(eval_iterations, val_acc_hist, 'r-', label='Validation Accuracy', linewidth=2)
        ax1.set_xlabel('Iteration')
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Training and Validation Accuracy Over Time')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 绘制损失曲线
        ax2.plot(loss_hist)
        ax2.set_xlabel('Iteration')
        ax2.set_ylabel('Loss')
        ax2.set_title('Training Loss Over Time')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # 保存图片
        plot_file = os.path.join(output_dir, f"svm_training_curves_{timestamp}.png")
        plt.savefig(plot_file, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {plot_file}")
        plt.show()
        
    except ImportError:
        print("Matplotlib not available, skipping visualization")
    
    print(f"\nAll files saved with experiment ID: {timestamp}")
    print(f"Training completed with final validation accuracy: {final_val_acc:.4f}")

    # 逻辑斯特回归的随机梯度下降训练
    # TODO


if __name__ == '__main__':
    main()

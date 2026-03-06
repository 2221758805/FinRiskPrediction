"""
工具函数集合
提供内存优化、特征处理、模型评估等常用功能
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, precision_score, recall_score, f1_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os


def reduce_mem_usage(df, verbose=True):
    """
    减少DataFrame内存占用
    通过将数值列转换为最小可能的dtype来优化内存使用

    Parameters:
    -----------
    df : pd.DataFrame
        需要优化内存的DataFrame
    verbose : bool, default=True
        是否打印内存使用变化信息

    Returns:
    --------
    df : pd.DataFrame
        优化后的DataFrame
    """
    numerics = ['int16', 'int32', 'int64', 'float16', 'float32', 'float64']
    start_mem = df.memory_usage().sum() / 1024**2

    for col in df.columns:
        col_type = df[col].dtypes
        if col_type in numerics:
            c_min = df[col].min()
            c_max = df[col].max()

            if str(col_type)[:3] == 'int':
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
                elif c_min > np.iinfo(np.int64).min and c_max < np.iinfo(np.int64).max:
                    df[col] = df[col].astype(np.int64)
            else:
                if c_min > np.finfo(np.float32).min and c_max < np.finfo(np.float32).max:
                    df[col] = df[col].astype(np.float32)
                else:
                    df[col] = df[col].astype(np.float64)

    end_mem = df.memory_usage().sum() / 1024**2
    if verbose:
        print(f'Memory usage decreased from {start_mem:.2f} MB to {end_mem:.2f} MB ({100 * (start_mem - end_mem) / start_mem:.1f}% reduction)')

    return df


def fill_missing_values(df, strategy='median'):
    """
    统一的缺失值填充函数

    Parameters:
    -----------
    df : pd.DataFrame
        需要填充缺失值的DataFrame
    strategy : str, default='median'
        填充策略: 'median' (中位数), 'mean' (均值), 'mode' (众数)

    Returns:
    --------
    df : pd.DataFrame
        填充后的DataFrame
    """
    df_filled = df.copy()

    for col in df_filled.columns:
        if df_filled[col].isnull().sum() > 0:
            if strategy == 'median':
                fill_value = df_filled[col].median()
            elif strategy == 'mean':
                fill_value = df_filled[col].mean()
            elif strategy == 'mode':
                fill_value = df_filled[col].mode()[0] if len(df_filled[col].mode()) > 0 else df_filled[col].median()
            else:
                fill_value = df_filled[col].median()

            df_filled[col].fillna(fill_value, inplace=True)
            print(f"Filled missing values in column '{col}' with {strategy} ({fill_value})")

    return df_filled


def create_missing_indicators(df, cols):
    """
    为指定列创建缺失标志特征

    Parameters:
    -----------
    df : pd.DataFrame
        原始DataFrame
    cols : list
        需要创建缺失标志的列名列表

    Returns:
    --------
    df : pd.DataFrame
        添加了缺失标志特征的DataFrame
    """
    df_with_indicators = df.copy()

    for col in cols:
        if col in df_with_indicators.columns and df_with_indicators[col].isnull().sum() > 0:
            df_with_indicators[f'{col}_is_missing'] = df_with_indicators[col].isnull().astype(int)
            print(f"Created missing indicator for column '{col}'")

    return df_with_indicators


def encode_categorical_features(df, cat_features, method='label'):
    """
    类别特征编码（label/onehot/target）

    Parameters:
    -----------
    df : pd.DataFrame
        需要编码的DataFrame
    cat_features : list
        需要编码的类别特征列名列表
    method : str, default='label'
        编码方法: 'label' (标签编码), 'onehot' (独热编码), 'target' (目标编码)

    Returns:
    --------
    df_encoded : pd.DataFrame
        编码后的DataFrame
    encoders : dict
        编码器字典（用于后续转换）
    """
    df_encoded = df.copy()
    encoders = {}

    if method == 'label':
        for col in cat_features:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                encoders[col] = le
                print(f"Label encoded column '{col}'")

    elif method == 'onehot':
        df_encoded = pd.get_dummies(df_encoded, columns=cat_features, drop_first=True)
        print(f"One-hot encoded columns: {cat_features}")

    elif method == 'target':
        # 目标编码需要目标变量，这里仅提供框架
        print("Target encoding requires target variable. Please implement separately.")

    return df_encoded, encoders


def extract_date_features(df, date_col, prefix=''):
    """
    从日期列提取年、月、日等特征

    Parameters:
    -----------
    df : pd.DataFrame
        包含日期列的DataFrame
    date_col : str
        日期列名
    prefix : str, default=''
        新特征列名前缀

    Returns:
    --------
    df : pd.DataFrame
        添加了日期特征的DataFrame
    """
    df_with_dates = df.copy()

    if date_col in df_with_dates.columns:
        df_with_dates[date_col] = pd.to_datetime(df_with_dates[date_col])

        if prefix == '':
            prefix = date_col + '_'

        df_with_dates[f'{prefix}year'] = df_with_dates[date_col].dt.year
        df_with_dates[f'{prefix}month'] = df_with_dates[date_col].dt.month
        df_with_dates[f'{prefix}quarter'] = df_with_dates[date_col].dt.quarter
        df_with_dates[f'{prefix}dayofweek'] = df_with_dates[date_col].dt.dayofweek
        df_with_dates[f'{prefix}day'] = df_with_dates[date_col].dt.day
        df_with_dates[f'{prefix}is_weekend'] = df_with_dates[date_col].dt.dayofweek.isin([5, 6]).astype(int)

        print(f"Extracted date features from column '{date_col}'")

    return df_with_dates


def calculate_credit_history(df, issue_date_col='issueDate', earliest_date_col='earliesCreditLine'):
    """
    计算信用历史长度

    Parameters:
    -----------
    df : pd.DataFrame
        包含日期列的DataFrame
    issue_date_col : str, default='issueDate'
        贷款发放日期列名
    earliest_date_col : str, default='earliesCreditLine'
        最早信用记录日期列名

    Returns:
    --------
    df : pd.DataFrame
        添加了信用历史特征的DataFrame
    """
    df_with_history = df.copy()

    if issue_date_col in df_with_history.columns and earliest_date_col in df_with_history.columns:
        df_with_history[issue_date_col] = pd.to_datetime(df_with_history[issue_date_col])
        df_with_history[earliest_date_col] = pd.to_datetime(df_with_history[earliest_date_col])

        df_with_history['credit_history_length'] = (df_with_history[issue_date_col].dt.year -
                                                      df_with_history[earliest_date_col].dt.year)
        df_with_history['credit_history_months'] = ((df_with_history[issue_date_col] -
                                                       df_with_history[earliest_date_col]).dt.days / 30).astype(int)

        print("Calculated credit history features")

    return df_with_history


def evaluate_model(y_true, y_pred_proba, y_pred=None, model_name=""):
    """
    统一的模型评估函数（AUC, Precision, Recall, F1）

    Parameters:
    -----------
    y_true : array-like
        真实标签
    y_pred_proba : array-like
        预测概率
    y_pred : array-like, optional
        预测标签（如果提供则计算精确率、召回率等）
    model_name : str, default=""
        模型名称（用于显示）

    Returns:
    --------
    metrics : dict
        包含各项指标的字典
    """
    metrics = {}

    # 计算AUC
    auc = roc_auc_score(y_true, y_pred_proba)
    metrics['auc'] = auc
    print(f"{model_name}AUC: {auc:.4f}")

    # 如果提供了预测标签，计算其他指标
    if y_pred is not None:
        precision = precision_score(y_true, y_pred)
        recall = recall_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred)
        accuracy = accuracy_score(y_true, y_pred)

        metrics.update({
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy
        })

        print(f"{model_name}Precision: {precision:.4f}")
        print(f"{model_name}Recall: {recall:.4f}")
        print(f"{model_name}F1 Score: {f1:.4f}")
        print(f"{model_name}Accuracy: {accuracy:.4f}")

    return metrics


def plot_roc_curve(y_true, y_pred_proba, model_name="", save_path=None):
    """
    绘制ROC曲线

    Parameters:
    -----------
    y_true : array-like
        真实标签
    y_pred_proba : array-like
        预测概率
    model_name : str, default=""
        模型名称
    save_path : str, optional
        保存路径
    """
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    auc = roc_auc_score(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'{model_name}AUC = {auc:.4f}')
    plt.plot([0, 1], [0, 1], 'k--', label='Random')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"ROC curve saved to {save_path}")
    else:
        plt.show()


def plot_feature_importance(importances, feature_names, top_n=20, title="Feature Importance", save_path=None):
    """
    绘制特征重要性图

    Parameters:
    -----------
    importances : array-like
        特征重要性值
    feature_names : list
        特征名称列表
    top_n : int, default=20
        显示前N个特征
    title : str, default="Feature Importance"
        图标题
    save_path : str, optional
        保存路径
    """
    # 创建DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    })

    # 排序并取前top_n
    importance_df = importance_df.sort_values('importance', ascending=False).head(top_n)

    # 绘图
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=importance_df)
    plt.title(title)
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Feature importance plot saved to {save_path}")
    else:
        plt.show()


def plot_precision_recall_curve(y_true, y_pred_proba, model_name="", save_path=None):
    """
    绘制PR曲线

    Parameters:
    -----------
    y_true : array-like
        真实标签
    y_pred_proba : array-like
        预测概率
    model_name : str, default=""
        模型名称
    save_path : str, optional
        保存路径
    """
    precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=model_name)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'Precision-Recall Curve - {model_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"PR curve saved to {save_path}")
    else:
        plt.show()


def save_submission(preds, test_ids, filename='submission.csv', output_dir='.'):
    """
    保存提交文件

    Parameters:
    -----------
    preds : array-like
        预测概率
    test_ids : array-like
        测试集ID
    filename : str, default='submission.csv'
        文件名
    output_dir : str, default='.'
        输出目录
    """
    submission = pd.DataFrame({
        'id': test_ids,
        'isDefault': preds
    })

    # 确保目录存在
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    # 保存
    submission.to_csv(filepath, index=False)
    print(f"Submission saved to {filepath}")
    print(f"Submission shape: {submission.shape}")
    print(f"Sample predictions:\n{submission.head()}")


def save_model(model, filename='model.pkl', output_dir='models'):
    """
    保存模型

    Parameters:
    -----------
    model : object
        需要保存的模型
    filename : str, default='model.pkl'
        模型文件名
    output_dir : str, default='models'
        输出目录
    """
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)

    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath):
    """
    加载模型

    Parameters:
    -----------
    filepath : str
        模型文件路径

    Returns:
    --------
    model : object
        加载的模型
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


def get_categorical_columns(df, exclude_cols=None):
    """
    自动识别类别特征列

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame
    exclude_cols : list, optional
        需要排除的列

    Returns:
    --------
    cat_cols : list
        类别特征列名列表
    """
    if exclude_cols is None:
        exclude_cols = []

    cat_cols = []
    for col in df.columns:
        if col in exclude_cols:
            continue

        if df[col].dtype == 'object' or (df[col].dtype.name == 'category'):
            cat_cols.append(col)
        elif df[col].nunique() < 20:  # 数值型但唯一值较少
            cat_cols.append(col)

    return cat_cols


def log_transform_features(df, cols):
    """
    对指定列进行对数变换

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame
    cols : list
        需要进行对数变换的列名列表

    Returns:
    --------
    df_transformed : pd.DataFrame
        变换后的DataFrame
    """
    df_transformed = df.copy()

    for col in cols:
        if col in df_transformed.columns:
            # 添加一个小常数避免对0取对数
            df_transformed[f'{col}_log'] = np.log1p(df_transformed[col])
            print(f"Applied log transformation to column '{col}'")

    return df_transformed

"""
🔍 工具函数集合模块

【功能说明】
本模块提供金融风险预测项目中常用的工具函数，包括内存优化、缺失值处理、
特征编码、日期特征提取、模型评估、可视化等通用功能。这些函数被其他模块复用，
确保代码的一致性和可维护性。

【对模型训练的影响】
- 内存效率：通过reduce_mem_usage函数优化内存使用，支持大型数据集处理
- 数据质量：提供统一的缺失值处理和特征编码接口，确保数据一致性
- 评估标准化：提供统一的模型评估和可视化函数，便于结果比较
- 开发效率：减少重复代码，提高开发速度和代码质量
- 可维护性：集中管理通用功能，便于bug修复和功能扩展

【使用场景和注意事项】
- 被所有其他模块导入使用，是项目的基础工具库
- 内存优化函数在加载大型数据集后立即调用
- 特征处理函数需要根据具体数据特点选择合适的参数
- 评估函数支持多种指标计算，适用于不平衡数据场景
- 可视化函数会自动保存图表，便于结果追溯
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
    🔍 减少DataFrame内存占用

    【功能说明】
    通过将数值列转换为最小可能的dtype来优化内存使用，显著减少大型数据集的内存占用。
    该函数自动分析每列的数值范围，选择合适的整数或浮点数类型，平衡内存效率和数值精度。

    【参数详解】
    -----------
    df : pd.DataFrame, 必需
        需要优化内存的DataFrame

        为什么使用: 处理大型数据集（如本项目80万条记录）时，内存优化至关重要

        影响分析:
        - 对训练速度: 减少内存占用可提高数据处理速度，避免内存交换
        - 对模型准确性: 不影响模型准确性，仅改变数据存储格式
        - 对内存占用: 可减少50-80%的内存使用，对大型数据集效果显著
        - 其他影响: 提高系统稳定性，避免内存不足导致的程序崩溃

    verbose : bool, 默认=True
        是否打印内存使用变化信息

        为什么使用: 提供内存优化效果的反馈，便于监控和调试

        影响分析:
        - 对训练速度: 无影响
        - 对用户体验: 提供有用的信息反馈，增强透明度
        - 对日志大小: 增加少量输出信息

    【返回值】
    --------
    df : pd.DataFrame
        优化后的DataFrame，具有相同的逻辑内容但更小的内存占用

        影响: 为后续的数据处理和模型训练提供内存友好的数据表示

    【关键检查点】
    -----------
    1. 数值类型识别：识别int16/32/64和float16/32/64类型的列
    2. 范围分析：计算每列的最小值和最大值
    3. 类型选择：根据数值范围选择最小的合适数据类型
    4. 内存计算：计算优化前后的内存使用量

    【对模型训练的影响】
    -----------------
    - 内存效率：显著减少内存占用，支持更大规模的数据处理
    - 系统稳定性：避免内存不足导致的程序中断
    - 处理速度：减少内存交换，提高数据处理速度
    - 资源利用率：更高效地利用系统资源，支持并行处理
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
    🔍 统一的模型评估函数

    【功能说明】
    提供标准化的模型评估接口，计算AUC、精确率、召回率、F1分数等关键指标。
    特别针对金融风控场景的不平衡数据特点，以AUC为主要评估指标，
    同时支持其他分类指标的计算。

    【参数详解】
    -----------
    y_true : array-like, 必需
        真实标签

        为什么使用: 提供评估的基准，用于计算各项指标

        影响分析:
        - 对评估准确性: 真实标签的质量直接影响评估结果的可靠性
        - 对指标选择: 在不平衡数据中，某些指标（如准确率）可能具有误导性
        - 对业务理解: 帮助理解模型在不同类别上的表现差异

    y_pred_proba : array-like, 必需
        预测概率

        为什么使用: 用于计算AUC等基于概率的指标

        影响分析:
        - 对AUC计算: 预测概率的质量直接决定AUC值
        - 对阈值选择: 为后续的分类阈值选择提供基础
        - 对模型比较: 允许在不同阈值下比较模型性能

    y_pred : array-like, 可选
        预测标签（如果提供则计算精确率、召回率等）

        为什么使用: 用于计算基于硬分类的指标

        影响分析:
        - 对指标完整性: 提供更全面的模型评估视角
        - 对业务决策: 精确率和召回率对风控业务有直接指导意义
        - 对阈值敏感性: 显示特定阈值下的模型性能

    model_name : str, 默认=""
        模型名称（用于显示）

        为什么使用: 在多模型比较时提供清晰的标识

        影响分析:
        - 对结果可读性: 提高输出信息的可理解性
        - 对报告生成: 便于自动生成结构化的评估报告

    【返回值】
    --------
    metrics : dict
        包含各项指标的字典

        影响: 提供结构化的评估结果，便于程序化处理和比较

    【关键检查点】
    -----------
    1. AUC计算：使用roc_auc_score计算ROC曲线下面积
    2. 条件指标计算：仅在提供y_pred时计算精确率、召回率等
    3. 结果打印：格式化输出各项指标值
    4. 字典构建：返回包含所有计算指标的字典

    【对模型训练的影响】
    -----------------
    - 评估标准化：确保所有模型使用相同的评估标准
    - 决策支持：为模型选择和阈值调整提供数据支持
    - 问题诊断：通过不同指标的对比，识别模型的优缺点
    - 业务对齐：帮助将技术指标与业务需求（如风险控制）对齐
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

"""
探索性数据分析 (EDA)
分析数据分布、缺失值、相关性等
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import reduce_mem_usage

# 设置中文字体，避免乱码
plt.rcParams['font.sans-serif'] = [
    'SimHei',        # Windows简体
    'Heiti TC',      # macOS简体/繁体
    'STHeiti',       # macOS简体
    'Arial Unicode MS',  # 通用Unicode字体
    'DejaVu Sans',   # Linux
    'PingFang SC',   # macOS苹方
    'Hiragino Sans GB'   # macOS冬青黑体
]
plt.rcParams['axes.unicode_minus'] = False  # 正确显示负号
plt.rcParams['figure.figsize'] = (10, 6)    # 默认图形大小


def load_and_preview_data(train_path='data/train.csv', test_path='data/testA.csv'):
    """
    加载数据并进行初步预览

    Parameters:
    -----------
    train_path : str
        训练集路径
    test_path : str
        测试集路径

    Returns:
    --------
    train : pd.DataFrame
        训练集
    test : pd.DataFrame
        测试集
    """
    print("=" * 60)
    print("数据加载与预览")
    print("=" * 60)

    # 加载数据
    print(f"\n[1] 加载数据...")
    print(f"训练集路径: {train_path}")
    print(f"测试集路径: {test_path}")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    print(f"\n✓ 训练集加载完成: {train.shape[0]:,} 条, {train.shape[1]} 列")
    print(f"✓ 测试集加载完成: {test.shape[1]:,} 条, {test.shape[1]} 列")

    # 基本信息
    print("\n[2] 数据基本信息:")
    print("\n--- 训练集 ---")
    print(f"前5行预览:\n{train.head()}")
    print(f"\n数据类型:\n{train.dtypes}")

    print("\n--- 测试集 ---")
    print(f"前5行预览:\n{test.head()}")
    print(f"\n数据类型:\n{test.dtypes}")

    # 确保数据类型一致
    print("\n[3] 检查特征一致性:")
    train_features = set(train.columns) - {'isDefault'}
    test_features = set(test.columns) - {'id'}
    diff_features = train_features.symmetric_difference(test_features)

    if len(diff_features) == 0:
        print("✓ 训练集和测试集特征一致")
    else:
        print(f"✗ 特征不一致，差异特征: {diff_features}")

    return train, test


def analyze_target_distribution(train, save_dir='plots'):
    """
    分析目标变量分布

    Parameters:
    -----------
    train : pd.DataFrame
        训练集
    save_dir : str
        保存目录
    """
    print("\n" + "=" * 60)
    print("目标变量分析")
    print("=" * 60)

    # 检查目标变量是否存在
    if 'isDefault' not in train.columns:
        print("✗ 未找到目标变量 'isDefault'")
        return

    # 统计信息
    print("\n[1] 目标变量统计:")
    target_counts = train['isDefault'].value_counts()
    target_ratio = train['isDefault'].value_counts(normalize=True)

    print(f"未违约 (0): {target_counts[0]:,} 条 ({target_ratio[0]:.2%})")
    print(f"违约 (1): {target_counts[1]:,} 条 ({target_ratio[1]:.2%})")
    print(f"不平衡比例: {target_counts[0] / target_counts[1]:.2f}:1")

    # 可视化
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # 柱状图
    axes[0].bar(['未违约 (0)', '违约 (1)'], [target_counts[0], target_counts[1]], color=['green', 'red'])
    axes[0].set_title('目标变量分布 - 柱状图')
    axes[0].set_ylabel('样本数量')
    for i, v in enumerate([target_counts[0], target_counts[1]]):
        axes[0].text(i, v, f'{v:,}\n({target_ratio[i]:.1%})', ha='center', va='bottom')

    # 饼图
    axes[1].pie([target_counts[0], target_counts[1]], labels=['未违约 (0)', '违约 (1)'],
                autopct='%1.1f%%', colors=['green', 'red'], startangle=90)
    axes[1].set_title('目标变量分布 - 饼图')

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'target_distribution.png'), dpi=300, bbox_inches='tight')
    print(f"✓ 目标变量分布图已保存到 {save_dir}/target_distribution.png")
    plt.close()


def analyze_missing_values(train, test, save_dir='plots'):
    """
    分析缺失值情况

    Parameters:
    -----------
    train : pd.DataFrame
        训练集
    test : pd.DataFrame
        测试集
    save_dir : str
        保存目录
    """
    print("\n" + "=" * 60)
    print("缺失值分析")
    print("=" * 60)

    # 训练集缺失值
    print("\n[1] 训练集缺失值统计:")
    print("-" * 80)
    train_missing = train.isnull().sum()
    train_missing = train_missing[train_missing > 0]
    if len(train_missing) > 0:
        train_missing_pct = (train_missing / len(train)) * 100
        missing_df = pd.DataFrame({
            '特征名称': train_missing.index,
            '缺失数量': train_missing.values,
            '缺失比例(%)': train_missing_pct.values
        }).sort_values('缺失比例(%)', ascending=False)
        missing_df['缺失比例(%)'] = missing_df['缺失比例(%)'].round(2)

        print(missing_df.to_string(index=False))

        # 可视化
        plt.figure(figsize=(12, 6))
        sns.barplot(x=train_missing.index, y=train_missing_pct.values)
        plt.title('训练集缺失值比例')
        plt.ylabel('缺失比例 (%)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'train_missing_values.png'), dpi=300, bbox_inches='tight')
        plt.close()
    else:
        print("✓ 训练集无缺失值")

    # 测试集缺失值
    print("\n[2] 测试集缺失值统计:")
    print("-" * 80)
    test_missing = test.isnull().sum()
    test_missing = test_missing[test_missing > 0]
    if len(test_missing) > 0:
        test_missing_pct = (test_missing / len(test)) * 100
        missing_df = pd.DataFrame({
            '特征名称': test_missing.index,
            '缺失数量': test_missing.values,
            '缺失比例(%)': test_missing_pct.values
        }).sort_values('缺失比例(%)', ascending=False)
        missing_df['缺失比例(%)'] = missing_df['缺失比例(%)'].round(2)

        print(missing_df.to_string(index=False))
    else:
        print("✓ 测试集无缺失值")

    # 对比训练集和测试集的缺失模式
    print("\n[3] 缺失模式对比:")
    common_missing_cols = set(train_missing.index) & set(test_missing.index)
    print(f"训练集和测试集共同缺失的特征: {sorted(common_missing_cols)}")

    if len(common_missing_cols) > 0:
        comparison = pd.DataFrame({
            '特征名称': list(common_missing_cols),
            '训练集缺失比例(%)': train_missing_pct.loc[list(common_missing_cols)].values,
            '测试集缺失比例(%)': test_missing_pct.loc[list(common_missing_cols)].values
        })
        comparison = comparison.sort_values('训练集缺失比例(%)', ascending=False)
        comparison['训练集缺失比例(%)'] = comparison['训练集缺失比例(%)'].round(2)
        comparison['测试集缺失比例(%)'] = comparison['测试集缺失比例(%)'].round(2)

        print("\n缺失比例对比:")
        print(comparison.to_string(index=False))

        # 绘制对比图
        comparison.plot(kind='bar', figsize=(12, 6))
        plt.title('训练集与测试集缺失比例对比')
        plt.ylabel('缺失比例 (%)')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'missing_values_comparison.png'), dpi=300, bbox_inches='tight')
        plt.close()


def analyze_numerical_features(train, save_dir='plots'):
    """
    分析数值特征

    Parameters:
    -----------
    train : pd.DataFrame
        训练集
    save_dir : str
        保存目录
    """
    print("\n" + "=" * 60)
    print("数值特征分析")
    print("=" * 60)

    # 选择数值特征
    exclude_cols = ['id', 'isDefault']
    numerical_cols = train.select_dtypes(include=['int', 'float']).columns
    numerical_cols = [col for col in numerical_cols if col not in exclude_cols]

    print(f"\n[1] 共有 {len(numerical_cols)} 个数值特征:")
    print(numerical_cols[:10], "..." if len(numerical_cols) > 10 else "")

    # 基本统计
    print("\n[2] 数值特征基本统计:")
    stats = train[numerical_cols].describe().T
    # 添加中文列名
    stats = stats.rename(columns={
        'count': '数量',
        'mean': '均值',
        'std': '标准差',
        'min': '最小值',
        '25%': '25%分位数',
        '50%': '中位数',
        '75%': '75%分位数',
        'max': '最大值'
    })
    # 限制显示小数位数
    stats = stats.round(2)

    # 打印前10个特征
    if len(stats) > 10:
        print("（仅显示前10个特征）")
        print(stats.head(10).to_string())
        print(f"\n... 还有 {len(stats) - 10} 个特征")
    else:
        print(stats.to_string())

    # 选择关键特征进行可视化
    key_features = ['loanAmnt', 'interestRate', 'annualIncome', 'dti', 'ficoRangeLow', 'ficoRangeHigh']

    for feature in key_features:
        if feature in numerical_cols:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # 分布图
            sns.histplot(data=train, x=feature, hue='isDefault', bins=50, kde=True, ax=axes[0])
            axes[0].set_title(f'{feature} 分布 (按isDefault分组)')

            # 箱线图
            sns.boxplot(data=train, x='isDefault', y=feature, ax=axes[1])
            axes[1].set_title(f'{feature} 箱线图 (按isDefault分组)')
            axes[1].set_xlabel('isDefault')

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'{feature}_analysis.png'), dpi=300, bbox_inches='tight')
            plt.close()

    print(f"✓ 关键数值特征分析图已保存到 {save_dir}/")


def analyze_categorical_features(train, save_dir='plots'):
    """
    分析类别特征

    Parameters:
    -----------
    train : pd.DataFrame
        训练集
    save_dir : str
        保存目录
    """
    print("\n" + "=" * 60)
    print("类别特征分析")
    print("=" * 60)

    # 识别类别特征
    categorical_cols = train.select_dtypes(include=['object']).columns.tolist()
    exclude_cols = ['id', 'isDefault', 'issueDate', 'earliesCreditLine']
    categorical_cols = [col for col in categorical_cols if col not in exclude_cols]

    print(f"\n[1] 共有 {len(categorical_cols)} 个类别特征:")
    print(categorical_cols)

    # 分析关键类别特征
    key_features = ['grade', 'subGrade', 'homeOwnership', 'employmentLength', 'purpose']

    for feature in key_features:
        if feature in categorical_cols:
            print(f"\n[2] 特征 '{feature}' 分析:")

            # 统计每个类别的数量和违约率
            feature_stats = train.groupby(feature).agg({
                'isDefault': ['count', 'mean', 'sum']
            }).reset_index()
            feature_stats.columns = [feature, 'count', 'default_rate', 'default_count']
            feature_stats = feature_stats.sort_values('count', ascending=False)

            # 重命名列名为中文
            feature_stats_display = feature_stats.copy()
            feature_stats_display.columns = [feature, '样本数量', '违约率', '违约数量']
            feature_stats_display['违约率'] = (feature_stats_display['违约率'] * 100).round(2)
            feature_stats_display['违约率'] = feature_stats_display['违约率'].astype(str) + '%'

            print(f"\n{feature_stats_display.to_string(index=False)}")

            # 可视化
            fig, axes = plt.subplots(1, 2, figsize=(16, 6))

            # 类别分布
            top_n = min(10, len(feature_stats))
            sns.barplot(data=feature_stats.head(top_n), x=feature, y='count', ax=axes[0])
            axes[0].set_title(f'{feature} 分布 (Top {top_n})')
            axes[0].set_xlabel(feature)
            axes[0].set_ylabel('样本数量')
            axes[0].tick_params(axis='x', rotation=45)

            # 违约率
            sns.barplot(data=feature_stats.head(top_n), x=feature, y='default_rate', ax=axes[1])
            axes[1].set_title(f'{feature} 违约率 (Top {top_n})')
            axes[1].set_xlabel(feature)
            axes[1].set_ylabel('违约率')
            axes[1].tick_params(axis='x', rotation=45)
            axes[1].set_ylim(0, max(feature_stats['default_rate']) * 1.2)

            plt.tight_layout()
            plt.savefig(os.path.join(save_dir, f'{feature}_analysis.png'), dpi=300, bbox_inches='tight')
            plt.close()


def analyze_correlation(train, save_dir='plots'):
    """
    分析特征相关性

    Parameters:
    -----------
    train : pd.DataFrame
        训练集
    save_dir : str
        保存目录
    """
    print("\n" + "=" * 60)
    print("相关性分析")
    print("=" * 60)

    # 选择数值特征
    exclude_cols = ['id', 'isDefault']
    numerical_cols = train.select_dtypes(include=['int', 'float']).columns
    numerical_cols = [col for col in numerical_cols if col not in exclude_cols]
    numerical_cols = [col for col in numerical_cols if col != 'isDefault']

    # 计算相关性矩阵
    corr_matrix = train[numerical_cols + ['isDefault']].corr()

    # 与isDefault相关的特征
    target_corr = corr_matrix['isDefault'].sort_values(ascending=False)
    print("\n[1] 与isDefault最相关的特征 (按绝对值排序，前15个):")
    print("-" * 60)
    corr_series = target_corr.abs().sort_values(ascending=False).head(15)
    # 创建带中文列名的DataFrame
    corr_df = pd.DataFrame({
        '特征名称': corr_series.index,
        '相关系数': target_corr.loc[corr_series.index].values,
        '绝对值': corr_series.values
    })
    corr_df['相关系数'] = corr_df['相关系数'].round(4)
    corr_df['绝对值'] = corr_df['绝对值'].round(4)

    print(corr_df.to_string(index=False))

    # 可视化相关性热力图
    plt.figure(figsize=(16, 14))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True, linewidths=0.5)
    plt.title('特征相关性热力图')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 与isDefault相关的条形图
    plt.figure(figsize=(12, 8))
    target_corr_no_target = target_corr.drop('isDefault')
    colors = ['red' if x < 0 else 'green' for x in target_corr_no_target]
    target_corr_no_target.plot(kind='bar', color=colors)
    plt.title('特征与isDefault的相关性')
    plt.ylabel('相关系数')
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'target_correlation.png'), dpi=300, bbox_inches='tight')
    plt.close()


def generate_summary_report(train, test, save_dir='plots'):
    """
    生成综合分析报告

    Parameters:
    -----------
    train : pd.DataFrame
        训练集
    test : pd.DataFrame
        测试集
    save_dir : str
        保存目录
    """
    print("\n" + "=" * 60)
    print("综合分析报告")
    print("=" * 60)

    report = []

    report.append("=" * 60)
    report.append("天池金融风险预测 - 探索性数据分析报告")
    report.append("=" * 60)
    report.append(f"\n生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # 数据规模
    report.append("\n\n1. 数据规模")
    report.append("-" * 60)
    report.append(f"训练集: {train.shape[0]:,} 条, {train.shape[1]} 列")
    report.append(f"测试集: {test.shape[0]:,} 条, {test.shape[1]} 列")

    # 目标变量
    report.append("\n\n2. 目标变量 (isDefault)")
    report.append("-" * 60)
    target_counts = train['isDefault'].value_counts()
    report.append(f"未违约 (0): {target_counts[0]:,} ({target_counts[0] / len(train):.2%})")
    report.append(f"违约 (1): {target_counts[1]:,} ({target_counts[1] / len(train):.2%})")
    report.append(f"不平衡比例: {target_counts[0] / target_counts[1]:.2f}:1")

    # 缺失值
    report.append("\n\n3. 缺失值情况")
    report.append("-" * 60)
    train_missing = train.isnull().sum()
    train_missing = train_missing[train_missing > 0]
    if len(train_missing) > 0:
        report.append(f"训练集有 {len(train_missing)} 个特征存在缺失值")
        for col, count in train_missing.sort_values(ascending=False).head(10).items():
            pct = count / len(train) * 100
            report.append(f"  - {col}: {count} ({pct:.2f}%)")
    else:
        report.append("训练集无缺失值")

    # 类别特征
    report.append("\n\n4. 类别特征")
    report.append("-" * 60)
    categorical_cols = train.select_dtypes(include=['object']).columns.tolist()
    exclude_cols = ['id', 'isDefault', 'issueDate', 'earliesCreditLine']
    categorical_cols = [col for col in categorical_cols if col not in exclude_cols]
    report.append(f"共 {len(categorical_cols)} 个类别特征: {categorical_cols}")

    # 数值特征
    report.append("\n\n5. 数值特征")
    report.append("-" * 60)
    numerical_cols = train.select_dtypes(include=['int', 'float']).columns.tolist()
    numerical_cols = [col for col in numerical_cols if col not in ['id', 'isDefault']]
    report.append(f"共 {len(numerical_cols)} 个数值特征")
    report.append(f"关键特征: loanAmnt, interestRate, annualIncome, dti, ficoRangeLow/High")

    # 建议
    report.append("\n\n6. 处理建议")
    report.append("-" * 60)
    report.append("• 类别不平衡: 设置 scale_pos_weight=4 或使用采样方法")
    report.append("• 缺失值: employmentLength 和匿名特征需要处理")
    report.append("• 特征工程: 提取日期特征、计算信用历史长度")
    report.append("• 特征编码: grade/subGrade 有序编码，其他类别特征 One-Hot 或 Target 编码")
    report.append("• 模型选择: 优先尝试 LightGBM/XGBoost")

    # 保存报告
    os.makedirs(save_dir, exist_ok=True)
    report_path = os.path.join(save_dir, 'eda_report.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))

    print(f"\n✓ 综合分析报告已保存到 {report_path}")
    print("\n" + "=" * 60)


def main():
    """
    主函数
    """
    print("🚀 启动探索性数据分析...")

    # 加载数据
    train, test = load_and_preview_data()

    # 内存优化
    print("\n[内存优化]")
    train = reduce_mem_usage(train)
    test = reduce_mem_usage(test)

    # 分析
    analyze_target_distribution(train)
    analyze_missing_values(train, test)
    analyze_numerical_features(train)
    analyze_categorical_features(train)
    analyze_correlation(train)
    generate_summary_report(train, test)

    print("\n" + "=" * 60)
    print("✅ 探索性数据分析完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()

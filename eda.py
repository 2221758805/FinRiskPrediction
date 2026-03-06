"""
🔍 探索性数据分析 (EDA) 模块

【功能说明】
本模块负责金融风险预测数据的全面探索性分析，通过系统性的数据检查和可视化，
为后续的特征工程和模型训练提供关键洞察。主要目标是理解数据分布、识别潜在问题、
发现重要模式，并为建模决策提供数据驱动的依据。

【对模型训练的影响】
- 类别不平衡检测：量化违约与非违约样本的比例，指导后续采用合适的类别权重或采样策略
- 缺失值模式分析：识别缺失特征及其分布规律，制定针对性的缺失值处理方案
- 特征相关性发现：找出与目标变量高度相关的特征，以及特征间的冗余关系，优化特征选择
- 分布特性理解：分析数值和类别特征的分布特点，指导特征变换和编码策略
- 异常值检测：识别潜在的异常样本或特征值，避免对模型训练产生负面影响

【使用场景和注意事项】
- 在项目初期必须运行，为后续步骤提供基础认知
- 分析结果应保存为可视化图表和文本报告，便于团队协作和结果追溯
- 内存占用较大（数据集约80万条记录），建议在内存充足的环境中运行
- 图表输出依赖matplotlib的中文字体配置，确保系统支持中文显示
- 分析过程会创建plots目录存储可视化结果，请确保有写入权限
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from utils import reduce_mem_usage

# 设置中文字体,避免乱码
# 影响: 确保中文标签正确显示,避免图表出现乱码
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
    🔍 加载数据并进行初步预览

    【功能说明】
    读取训练集和测试集,进行数据完整性检查,验证特征一致性。
    这是EDA的第一步,确保数据可用性和一致性。

    【参数详解】
    -----------
    train_path : str, 默认='data/train.csv'
        训练集文件路径

        为什么使用: 指定训练数据的位置,支持用户自定义数据存储路径

        影响分析:
        - 对训练速度: 无直接影响,但路径错误会导致程序中断
        - 对模型准确性: 确保使用正确的训练数据,避免数据泄露
        - 对程序稳定性: 提供灵活性,支持不同目录结构

    test_path : str, 默认='data/testA.csv'
        测试集文件路径

        为什么使用: 指定测试数据的位置,便于验证训练集和测试集的一致性

        影响分析:
        - 对训练速度: 无直接影响
        - 对模型准确性: 确保特征空间一致,避免训练和预测阶段特征不匹配
        - 对程序稳定性: 提前发现特征差异,防止后续预测出错

    【返回值】
    --------
    train : pd.DataFrame
        训练集DataFrame,包含约80万条样本,47列特征

        影响: 是后续所有分析的基础数据源,任何问题都会影响整个分析流程

    test : pd.DataFrame
        测试集DataFrame,包含约20万条样本,46列特征(无标签)

        影响: 用于验证特征一致性,确保训练和预测使用的特征相同

    【关键检查点】
    -----------
    1. 数据规模检查: 打印样本数量和特征数量
    2. 数据类型检查: 显示各列数据类型
    3. 特征一致性检查: 对比训练集和测试集的特征差异

    【对模型训练的影响】
    -----------------
    - 早期发现问题: 特征不一致会在训练前被发现,避免训练完成才发现问题
    - 数据完整性: 确保没有意外的数据损坏或格式错误
    - 节省时间: 避免在错误的数据上浪费训练时间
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
    🔍 分析目标变量分布

    【功能说明】
    深入分析目标变量isDefault的分布情况，包括类别不平衡程度的量化、可视化展示，
    以及对后续建模策略的影响评估。这是金融风控场景中的关键步骤，因为违约样本通常远少于正常样本。

    【参数详解】
    -----------
    train : pd.DataFrame, 必需
        训练集DataFrame，包含目标变量isDefault列

        为什么使用: 提供目标变量的真实分布数据，用于分析和可视化

        影响分析:
        - 对训练速度: 无直接影响，但分析结果会影响后续模型选择
        - 对模型准确性: 直接影响类别权重设置，避免模型偏向多数类
        - 对内存占用: 需要额外存储统计信息，但影响很小
        - 其他影响: 决定是否需要采用过采样、欠采样或代价敏感学习等策略

    save_dir : str, 默认='plots'
        可视化图表的保存目录

        为什么使用: 将分析结果持久化保存，便于后续查看和分享

        影响分析:
        - 对训练速度: 无影响
        - 对模型准确性: 无直接影响，但有助于团队协作和结果验证
        - 对磁盘空间: 创建约2-3个图片文件，占用空间很小
        - 其他影响: 提高项目可重现性和文档完整性

    【返回值】
    --------
    None : 无返回值

        影响: 该函数主要产生副作用（保存图表和打印信息），不返回计算结果

    【关键检查点】
    -----------
    1. 目标变量存在性检查：验证'isDefault'列是否存在
    2. 类别统计计算：计算0和1类别的数量及比例
    3. 不平衡比例计算：量化正负样本的比例关系
    4. 双重可视化：同时生成柱状图和饼图，从不同角度展示分布

    【对模型训练的影响】
    -----------------
    - 类别权重设置：根据不平衡比例确定scale_pos_weight参数值
    - 评估指标选择：在不平衡数据中，AUC比准确率更可靠
    - 采样策略决策：如果不平衡严重（>10:1），可能需要考虑SMOTE等过采样方法
    - 模型选择指导：树模型通常对不平衡数据处理较好，但需要适当调整参数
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
    🔍 分析缺失值情况

    【功能说明】
    全面分析训练集和测试集中的缺失值模式，包括缺失特征识别、缺失比例计算、
    训练集与测试集缺失模式对比。这有助于制定针对性的缺失值处理策略，
    避免因缺失值处理不当导致的数据泄露或信息损失。

    【参数详解】
    -----------
    train : pd.DataFrame, 必需
        训练集DataFrame

        为什么使用: 提供训练数据的缺失值信息，用于分析和制定处理策略

        影响分析:
        - 对训练速度: 缺失值过多会增加预处理时间，但能提高模型稳定性
        - 对模型准确性: 合理处理缺失值可显著提升模型性能，避免偏差
        - 对内存占用: 需要额外存储缺失值统计信息，但影响很小
        - 其他影响: 影响特征工程策略，如是否创建缺失标志特征

    test : pd.DataFrame, 必需
        测试集DataFrame

        为什么使用: 提供测试数据的缺失值信息，确保训练和测试阶段处理一致

        影响分析:
        - 对训练速度: 无直接影响
        - 对模型准确性: 确保训练和测试阶段缺失值处理方式一致，避免分布偏移
        - 对程序稳定性: 防止测试时因未处理的缺失值导致预测失败
        - 其他影响: 帮助识别数据收集过程中的系统性问题

    save_dir : str, 默认='plots'
        可视化图表保存目录

        为什么使用: 将缺失值分析结果持久化，便于后续参考和团队协作

        影响分析:
        - 对磁盘空间: 创建2-3个图片文件，占用空间很小
        - 对项目质量: 提高分析过程的可追溯性和文档完整性

    【返回值】
    --------
    None : 无返回值

        影响: 该函数主要产生副作用（保存图表、打印信息），不返回计算结果

    【关键检查点】
    -----------
    1. 训练集缺失值统计：识别所有含缺失值的特征及其缺失比例
    2. 测试集缺失值统计：同样分析测试集的缺失情况
    3. 缺失模式对比：找出训练集和测试集共同缺失的特征
    4. 可视化展示：生成缺失值比例图和对比图

    【对模型训练的影响】
    -----------------
    - 缺失值处理策略：根据缺失比例决定填充策略（中位数、众数、模型预测等）
    - 特征工程决策：对于高缺失率特征，可能需要创建缺失标志特征
    - 数据质量评估：缺失模式可能反映数据质量问题，影响模型可靠性
    - 特征选择指导：完全缺失或缺失率过高的特征可能需要剔除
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
    🔍 分析数值特征

    【功能说明】
    对数值型特征进行深入分析，包括基本统计信息、分布特性、与目标变量的关系等。
    重点关注关键业务特征（如贷款金额、利率、年收入等）的分布模式和预测能力，
    为后续的特征变换、异常值处理和特征选择提供依据。

    【参数详解】
    -----------
    train : pd.DataFrame, 必需
        训练集DataFrame，包含数值特征和目标变量

        为什么使用: 提供数值特征的原始数据，用于统计分析和可视化

        影响分析:
        - 对训练速度: 分析过程本身不直接影响训练速度，但结果指导的特征工程会影响
        - 对模型准确性: 识别重要的数值特征和合适的变换方式，显著提升模型性能
        - 对内存占用: 需要存储统计信息和图表，但影响很小
        - 其他影响: 帮助理解业务逻辑，发现数据质量问题

    save_dir : str, 默认='plots'
        可视化图表保存目录

        为什么使用: 将分析结果持久化保存，便于后续参考和团队协作

        影响分析:
        - 对磁盘空间: 为每个关键特征创建2个图表，总占用空间适中
        - 对项目质量: 提高分析过程的可追溯性和结果验证能力

    【返回值】
    --------
    None : 无返回值

        影响: 该函数主要产生副作用（保存图表、打印信息），不返回计算结果

    【关键检查点】
    -----------
    1. 数值特征识别：自动识别除id和isDefault外的所有数值列
    2. 基本统计计算：计算均值、标准差、分位数等统计量
    3. 关键特征选择：重点关注loanAmnt、interestRate、annualIncome等业务特征
    4. 双重视觉化：同时生成分布图（按目标变量分组）和箱线图

    【对模型训练的影响】
    -----------------
    - 特征变换决策：根据分布偏斜程度决定是否进行对数变换等
    - 异常值处理：通过箱线图识别异常值，决定截断或处理策略
    - 特征重要性初步评估：通过分布差异判断特征的预测能力
    - 缩放策略选择：根据数值范围和分布决定是否需要标准化或归一化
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
    🔍 分析类别特征

    【功能说明】
    对类别型特征进行深入分析，包括类别分布、各类别的违约率、类别数量统计等。
    重点关注关键业务类别特征（如贷款等级grade、子等级subGrade、住房情况homeOwnership等），
    为后续的编码策略（有序编码、独热编码、目标编码等）提供决策依据。

    【参数详解】
    -----------
    train : pd.DataFrame, 必需
        训练集DataFrame，包含类别特征和目标变量

        为什么使用: 提供类别特征的原始数据，用于分布分析和违约率计算

        影响分析:
        - 对训练速度: 分析过程本身不直接影响训练速度，但结果指导的编码策略会影响
        - 对模型准确性: 选择合适的编码方式对模型性能有显著影响，特别是有序特征
        - 对内存占用: 类别特征编码可能增加特征维度，影响内存使用
        - 其他影响: 帮助理解业务规则，如不同贷款等级的风险差异

    save_dir : str, 默认='plots'
        可视化图表保存目录

        为什么使用: 将分析结果持久化保存，便于后续参考和团队协作

        影响分析:
        - 对磁盘空间: 为每个关键类别特征创建2个图表，总占用空间适中
        - 对项目质量: 提高编码决策的可解释性和合理性

    【返回值】
    --------
    None : 无返回值

        影响: 该函数主要产生副作用（保存图表、打印信息），不返回计算结果

    【关键检查点】
    -----------
    1. 类别特征识别：自动识别object类型且非日期的列
    2. 关键特征选择：重点关注grade、subGrade、homeOwnership、employmentLength、purpose
    3. 违约率计算：按类别分组计算isDefault的均值（即违约率）
    4. 双重视觉化：同时生成类别分布图和违约率图

    【对模型训练的影响】
    -----------------
    - 编码策略选择：根据特征是否有序决定编码方式（grade/subGrade适合有序编码）
    - 特征重要性评估：通过违约率差异判断特征的预测能力
    - 稀有类别处理：识别样本量过少的类别，决定是否合并或删除
    - 特征工程启发：发现类别间的非线性关系，可能需要创建交互特征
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
    🔍 分析特征相关性

    【功能说明】
    计算数值特征间的相关性矩阵，以及各特征与目标变量isDefault的相关性。
    通过热力图和条形图可视化相关性模式，识别强相关特征对、冗余特征，
    以及最具预测能力的特征，为特征选择和降维提供依据。

    【参数详解】
    -----------
    train : pd.DataFrame, 必需
        训练集DataFrame，包含数值特征和目标变量

        为什么使用: 提供计算相关性的原始数据，识别特征间的关系模式

        影响分析:
        - 对训练速度: 相关性分析本身不直接影响训练速度，但结果指导的特征选择会影响
        - 对模型准确性: 移除冗余特征可减少过拟合，提升模型泛化能力
        - 对内存占用: 特征选择可减少特征维度，降低内存使用
        - 其他影响: 帮助理解特征间的业务逻辑关系

    save_dir : str, 默认='plots'
        可视化图表保存目录

        为什么使用: 将相关性分析结果持久化保存，便于后续参考和团队协作

        影响分析:
        - 对磁盘空间: 创建2个相关性图表，占用空间很小
        - 对项目质量: 提高特征选择决策的可解释性和科学性

    【返回值】
    --------
    None : 无返回值

        影响: 该函数主要产生副作用（保存图表、打印信息），不返回计算结果

    【关键检查点】
    -----------
    1. 数值特征筛选：排除id和isDefault，选择纯数值特征
    2. 相关性矩阵计算：计算所有数值特征（包括isDefault）的皮尔逊相关系数
    3. 目标变量相关性排序：按与isDefault的相关性绝对值排序，找出最重要的特征
    4. 双重视觉化：生成完整相关性热力图和目标变量相关性条形图

    【对模型训练的影响】
    -----------------
    - 特征选择指导：识别与目标变量高度相关的特征，优先保留
    - 冗余特征识别：发现高度相关的特征对，考虑移除其中一个以减少维度
    - 模型解释性：理解哪些特征对预测结果影响最大
    - 正则化策略：相关性分析结果可指导L1/L2正则化的强度选择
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
    🔍 生成综合分析报告

    【功能说明】
    整合所有EDA分析结果，生成结构化的文本报告，包含数据规模、目标变量分布、
    缺失值情况、特征类型统计、处理建议等关键信息。该报告作为项目文档的重要组成部分，
    为团队协作和后续开发提供全面的数据洞察。

    【参数详解】
    -----------
    train : pd.DataFrame, 必需
        训练集DataFrame

        为什么使用: 提供训练数据的完整信息，用于生成报告中的各项统计

        影响分析:
        - 对训练速度: 无直接影响
        - 对模型准确性: 通过系统性总结提升对数据的理解，间接影响模型质量
        - 对项目质量: 提高项目的可追溯性和文档完整性
        - 其他影响: 便于新成员快速了解项目数据特点

    test : pd.DataFrame, 必需
        测试集DataFrame

        为什么使用: 提供测试数据信息，确保报告涵盖完整的数据集情况

        影响分析:
        - 对训练速度: 无直接影响
        - 对模型准确性: 确保训练和测试数据的一致性认知
        - 对项目质量: 完整的数据集描述提高报告的实用性

    save_dir : str, 默认='plots'
        报告文件保存目录

        为什么使用: 将分析报告持久化保存，便于后续参考和分享

        影响分析:
        - 对磁盘空间: 创建一个文本文件，占用空间很小
        - 对项目质量: 提高分析过程的可重现性和团队协作效率

    【返回值】
    --------
    None : 无返回值

        影响: 该函数主要产生副作用（保存报告文件、打印信息），不返回计算结果

    【关键检查点】
    -----------
    1. 数据规模统计：记录训练集和测试集的样本数和特征数
    2. 目标变量分析：量化类别不平衡程度
    3. 缺失值汇总：列出主要缺失特征及其比例
    4. 特征类型统计：分类统计数值和类别特征数量
    5. 处理建议生成：基于分析结果提供具体的后续处理建议

    【对模型训练的影响】
    -----------------
    - 决策支持：为特征工程、模型选择、超参数调优等提供数据驱动的决策依据
    - 问题预警：提前识别潜在的数据质量问题，避免在错误假设下进行建模
    - 团队协作：标准化的报告格式便于团队成员共享理解和协调工作
    - 项目文档：作为项目的重要技术文档，支持后续的维护和优化工作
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
    🔍 EDA主函数

    【功能说明】
    执行完整的探索性数据分析流程，按顺序调用所有分析函数，生成全面的数据洞察。
    该函数作为EDA模块的入口点，协调各个分析步骤的执行顺序和数据传递。

    【参数详解】
    -----------
    无参数

        为什么使用: 作为独立的分析流程，不需要外部参数输入

        影响分析:
        - 对训练速度: EDA过程本身不参与模型训练，但为后续步骤提供基础
        - 对模型准确性: 通过深入理解数据特性，间接提升模型质量
        - 对内存占用: 需要同时加载训练集和测试集，内存占用较大（约200MB+）
        - 其他影响: 生成大量可视化图表和报告，占用磁盘空间

    【返回值】
    --------
    None : 无返回值

        影响: 该函数主要产生副作用（保存文件、打印信息），不返回计算结果

    【关键检查点】
    -----------
    1. 数据加载：调用load_and_preview_data加载原始数据
    2. 内存优化：应用reduce_mem_usage减少内存占用
    3. 目标变量分析：调用analyze_target_distribution分析类别不平衡
    4. 缺失值分析：调用analyze_missing_values分析缺失模式
    5. 数值特征分析：调用analyze_numerical_features分析数值特征
    6. 类别特征分析：调用analyze_categorical_features分析类别特征
    7. 相关性分析：调用analyze_correlation分析特征相关性
    8. 报告生成：调用generate_summary_report生成综合报告

    【对模型训练的影响】
    -----------------
    - 流程标准化：确保每次建模都经过完整的数据理解阶段
    - 质量保证：系统性的分析流程减少遗漏重要数据问题的风险
    - 效率提升：自动化的分析流程节省手动探索时间
    - 决策支持：为后续所有建模决策提供数据驱动的依据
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

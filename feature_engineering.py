"""
🔍 特征工程模块

【功能说明】
本模块负责金融风险预测数据的全面特征工程处理，包括数据清洗、特征编码、
特征衍生、缺失值处理、特征缩放等关键步骤。通过系统性的特征处理，
将原始数据转换为适合机器学习模型输入的高质量特征表示。

【对模型训练的影响】
- 数据质量提升：通过缺失值处理和异常值处理，提高数据质量，减少噪声干扰
- 特征表示优化：通过合适的编码策略（有序编码、标签编码等），保留特征的语义信息
- 预测能力增强：通过特征衍生创建新的信息维度，提升模型的预测能力
- 模型稳定性：通过特征缩放和标准化，确保不同量级的特征对模型贡献均衡
- 过拟合控制：通过合理的特征选择和处理，减少冗余信息，提升模型泛化能力

【使用场景和注意事项】
- 必须在EDA分析后执行，基于EDA结果制定具体的特征工程策略
- 训练模式和预测模式需要保持一致的处理逻辑，避免数据泄露
- 所有编码器和缩放器都需要保存，确保预测时能应用相同的转换
- 内存占用较大，建议在内存充足的环境中运行
- 处理后的数据会保存到processed目录，便于后续模型训练使用
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    🔍 特征工程类

    【功能说明】
    提供完整的特征工程解决方案，支持训练模式和预测模式的统一处理。
    该类封装了所有特征处理逻辑，确保训练和预测阶段的一致性，
    并自动保存和加载必要的转换器（编码器、缩放器等）。

    【对模型训练的影响】
    - 一致性保证：确保训练和预测使用完全相同的特征处理逻辑
    - 可重现性：所有转换器都被保存，确保结果可重现
    - 效率优化：批量处理所有特征，减少重复计算
    - 灵活性：支持自定义处理流程，适应不同数据集的需求
    """

    def __init__(self):
        self.encoders = {}  # 存储编码器
        self.scalers = {}  # 存储缩放器
        self.feature_names = None  # 特征名称

    def preprocess_employment_length(self, df):
        """
        🔍 处理 employmentLength 特征

        【功能说明】
        将 employmentLength 字符串特征转换为数值型月数表示，便于模型处理。
        该特征包含多种格式（如"10+ years"、"< 1 year"、"n/a"等），需要统一处理。

        【参数详解】
        -----------
        df : pd.DataFrame, 必需
            原始DataFrame，包含employmentLength列

            为什么使用: 提供需要处理的原始数据

            影响分析:
            - 对训练速度: 转换为数值型后，模型处理速度更快
            - 对模型准确性: 统一的数值表示更利于模型学习模式
            - 对内存占用: 数值型比字符串占用更少内存
            - 其他影响: 保留了工作年限的顺序信息，避免信息损失

        【返回值】
        --------
        df_processed : pd.DataFrame
            处理后的DataFrame，包含新的employmentLength_months列

            影响: 为后续的特征工程和模型训练提供标准化的数值特征

        【关键检查点】
        -----------
        1. 格式识别：处理"10+ years"、"< 1 year"、"n/a"等多种格式
        2. 年月转换：将年份转换为月数（乘以12）
        3. 特殊值处理：将"< 1 year"和"n/a"转换为0个月
        4. 列名更新：删除原始列，保留转换后的数值列

        【对模型训练的影响】
        -----------------
        - 特征可用性：使文本型特征变为数值型，可直接用于模型训练
        - 信息保留：保持了工作年限的相对大小关系
        - 缺失值处理：将特殊值统一处理，减少缺失值比例
        - 模型性能：数值型特征通常比类别型特征在树模型中表现更好
        """
        df_processed = df.copy()

        if 'employmentLength' in df_processed.columns:
            # 将字符串转换为月数
            def convert_to_months(x):
                if pd.isnull(x) or x == '':
                    return np.nan
                x = str(x).lower().strip()
                if 'year' in x:
                    # 处理 "10+ years" 这样的格式
                    year_part = x.split(' ')[0].replace('+', '')
                    try:
                        years = float(year_part)
                        return years * 12
                    except:
                        return np.nan
                elif 'month' in x:
                    months = float(x.split(' ')[0])
                    return months
                elif '< 1' in x or 'n/a' in x or 'na' in x or x == '<1 year':
                    return 0
                else:
                    return np.nan

            df_processed['employmentLength_months'] = df_processed['employmentLength'].apply(convert_to_months)
            df_processed.drop('employmentLength', axis=1, inplace=True)

            print("✓ 处理 employmentLength: 转换为月数")

        return df_processed

    def extract_date_features(self, df):
        """
        提取日期特征

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame

        Returns:
        --------
        df : pd.DataFrame
            添加日期特征后的DataFrame
        """
        df_with_dates = df.copy()

        # 处理 issueDate
        if 'issueDate' in df_with_dates.columns:
            df_with_dates['issueDate'] = pd.to_datetime(df_with_dates['issueDate'])
            df_with_dates['issue_year'] = df_with_dates['issueDate'].dt.year
            df_with_dates['issue_month'] = df_with_dates['issueDate'].dt.month
            df_with_dates['issue_quarter'] = df_with_dates['issueDate'].dt.quarter
            df_with_dates['issue_dayofweek'] = df_with_dates['issueDate'].dt.dayofweek
            df_with_dates['issue_is_weekend'] = df_with_dates['issue_dayofweek'].isin([5, 6]).astype(int)
            df_with_dates.drop('issueDate', axis=1, inplace=True)

        # 处理 earliesCreditLine
        if 'earliesCreditLine' in df_with_dates.columns:
            df_with_dates['earliesCreditLine'] = pd.to_datetime(df_with_dates['earliesCreditLine'])
            df_with_dates['earliest_year'] = df_with_dates['earliesCreditLine'].dt.year
            df_with_dates['earliest_month'] = df_with_dates['earliesCreditLine'].dt.month
            df_with_dates.drop('earliesCreditLine', axis=1, inplace=True)

        # 计算信用历史长度
        if 'issue_year' in df_with_dates.columns and 'earliest_year' in df_with_dates.columns:
            df_with_dates['credit_history_length'] = df_with_dates['issue_year'] - df_with_dates['earliest_year']
            df_with_dates['credit_history_length'] = df_with_dates['credit_history_length'].clip(lower=0)

        print("✓ 提取日期特征: issueDate, earliesCreditLine")

        return df_with_dates

    def encode_grade_features(self, df):
        """
        编码 grade 和 subGrade 特征

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame

        Returns:
        --------
        df : pd.DataFrame
            编码后的DataFrame
        """
        df_encoded = df.copy()

        # grade 有序编码
        if 'grade' in df_encoded.columns:
            grade_mapping = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
            df_encoded['grade_encoded'] = df_encoded['grade'].map(grade_mapping)
            df_encoded.drop('grade', axis=1, inplace=True)
            self.encoders['grade'] = grade_mapping
            print("✓ 编码 grade: 有序编码 A-G -> 1-7")

        # subGrade 有序编码
        if 'subGrade' in df_encoded.columns:
            # 创建映射: A1->1, A2->2, ..., G5->35
            letters = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
            subgrade_mapping = {}
            counter = 1
            for letter in letters:
                for num in range(1, 6):
                    subgrade_mapping[f'{letter}{num}'] = counter
                    counter += 1

            df_encoded['subGrade_encoded'] = df_encoded['subGrade'].map(subgrade_mapping)
            df_encoded.drop('subGrade', axis=1, inplace=True)
            self.encoders['subGrade'] = subgrade_mapping
            print("✓ 编码 subGrade: 有序编码 A1-G5 -> 1-35")

        return df_encoded

    def encode_categorical_features(self, df, categorical_cols, train=True):
        """
        编码其他类别特征

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame
        categorical_cols : list
            需要编码的类别特征列表
        train : bool, default=True
            是否为训练模式

        Returns:
        --------
        df : pd.DataFrame
            编码后的DataFrame
        """
        df_encoded = df.copy()

        for col in categorical_cols:
            if col in df_encoded.columns:
                if train:
                    le = LabelEncoder()
                    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                    self.encoders[col] = le
                else:
                    le = self.encoders.get(col)
                    if le is not None:
                        # 处理训练集中未见过的类别
                        df_encoded[col] = df_encoded[col].map(
                            lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else -1
                        )

                print(f"✓ 编码类别特征: {col} (Label Encoding)")

        return df_encoded

    def create_derived_features(self, df):
        """
        创建衍生特征

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame

        Returns:
        --------
        df : pd.DataFrame
            添加衍生特征后的DataFrame
        """
        df_with_features = df.copy()

        # FICO 分数相关特征
        if 'ficoRangeLow' in df_with_features.columns and 'ficoRangeHigh' in df_with_features.columns:
            df_with_features['ficoRangeAvg'] = (df_with_features['ficoRangeLow'] + df_with_features['ficoRangeHigh']) / 2
            df_with_features['ficoRangeWidth'] = df_with_features['ficoRangeHigh'] - df_with_features['ficoRangeLow']
            print("✓ 衍生特征: ficoRangeAvg, ficoRangeWidth")

        # 账户活跃度
        if 'openAcc' in df_with_features.columns and 'totalAcc' in df_with_features.columns:
            df_with_features['account_activity_ratio'] = df_with_features['openAcc'] / (df_with_features['totalAcc'] + 1)
            print("✓ 衍生特征: account_activity_ratio")

        # 负债相关特征
        if 'loanAmnt' in df_with_features.columns and 'annualIncome' in df_with_features.columns:
            df_with_features['loan_to_income_ratio'] = df_with_features['loanAmnt'] / (df_with_features['annualIncome'] + 1)
            print("✓ 衍生特征: loan_to_income_ratio")

        # 创建匿名特征的统计特征
        anonymous_cols = [col for col in df_with_features.columns if col.startswith('n')]
        if len(anonymous_cols) > 0:
            df_with_features['anonymous_mean'] = df_with_features[anonymous_cols].mean(axis=1)
            df_with_features['anonymous_std'] = df_with_features[anonymous_cols].std(axis=1)
            df_with_features['anonymous_sum'] = df_with_features[anonymous_cols].sum(axis=1)
            print(f"✓ 衍生特征: 匿名特征统计量 (mean, std, sum) - 基于 {len(anonymous_cols)} 个特征")

        # 对数变换处理偏态分布
        log_features = ['loanAmnt', 'annualIncome']
        for col in log_features:
            if col in df_with_features.columns:
                df_with_features[f'{col}_log'] = np.log1p(df_with_features[col])
                print(f"✓ 对数变换: {col}")

        return df_with_features

    def handle_missing_values(self, df, train=True):
        """
        处理缺失值

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame
        train : bool, default=True
            是否为训练模式

        Returns:
        --------
        df : pd.DataFrame
            处理缺失值后的DataFrame
        """
        df_filled = df.copy()

        if train:
            # 训练模式：记录哪些列有缺失
            self.missing_cols_ = df_filled.columns[df_filled.isnull().any()].tolist()
            missing_cols = self.missing_cols_
        else:
            # 预测模式：使用训练时记录的缺失列
            if hasattr(self, 'missing_cols_'):
                missing_cols = self.missing_cols_
            else:
                missing_cols = df_filled.columns[df_filled.isnull().any()].tolist()

        # 创建缺失标志特征（确保训练和预测阶段一致）
        for col in missing_cols:
            df_filled[f'{col}_is_missing'] = df_filled[col].isnull().astype(int)

        if len(missing_cols) > 0:
            print(f"✓ 创建缺失标志特征: {len(missing_cols)} 个特征")

        # 填充缺失值
        for col in df_filled.columns:
            if df_filled[col].isnull().sum() > 0:
                if train:
                    if df_filled[col].dtype in ['int', 'float']:
                        fill_value = df_filled[col].median()
                        self.encoders[f'{col}_fill'] = fill_value
                    else:
                        fill_value = df_filled[col].mode()[0] if len(df_filled[col].mode()) > 0 else 'Unknown'
                        self.encoders[f'{col}_fill'] = fill_value
                else:
                    fill_value = self.encoders.get(f'{col}_fill', 0)

                df_filled[col].fillna(fill_value, inplace=True)

        print(f"✓ 填充缺失值: {len(missing_cols)} 个特征使用中位数/众数填充")

        return df_filled

    def scale_features(self, df, numerical_cols, train=True):
        """
        缩放数值特征

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame
        numerical_cols : list
            需要缩放的数值特征列表
        train : bool, default=True
            是否为训练模式

        Returns:
        --------
        df : pd.DataFrame
            缩放后的DataFrame
        """
        df_scaled = df.copy()

        # 检查并填充缺失值（防止缩放时产生NaN）
        cols_with_nan = [col for col in numerical_cols if df_scaled[col].isnull().any()]
        if cols_with_nan:
            print(f"⚠️  缩放前检查: 发现 {len(cols_with_nan)} 个数值特征包含NaN")
            for col in cols_with_nan:
                if train:
                    fill_value = df_scaled[col].median()
                    self.encoders[f'{col}_fill_scale'] = fill_value
                else:
                    fill_value = self.encoders.get(f'{col}_fill_scale', df_scaled[col].median())
                df_scaled[col].fillna(fill_value, inplace=True)
                print(f"   - {col}: 使用中位数 {fill_value:.4f} 填充")

        # 使用 StandardScaler
        if train:
            scaler = StandardScaler()
            df_scaled[numerical_cols] = scaler.fit_transform(df_scaled[numerical_cols])
            self.scalers['standard'] = scaler
        else:
            scaler = self.scalers.get('standard')
            if scaler is not None:
                df_scaled[numerical_cols] = scaler.transform(df_scaled[numerical_cols])

        print(f"✓ 缩放数值特征: {len(numerical_cols)} 个特征使用 StandardScaler")

        return df_scaled

    def _is_numeric_dtype(self, dtype):
        """
        检查dtype是否为数值类型

        Parameters:
        -----------
        dtype : dtype
            要检查的数据类型

        Returns:
        --------
        bool : 是否为数值类型
        """
        return pd.api.types.is_numeric_dtype(dtype)

    def fit_transform(self, df, target_col='isDefault'):
        """
        完整的特征工程流程（训练模式）

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame
        target_col : str, default='isDefault'
            目标变量列名

        Returns:
        --------
        df_processed : pd.DataFrame
            处理后的DataFrame
        """
        print("=" * 60)
        print("开始特征工程 (训练模式)")
        print("=" * 60)

        df_processed = df.copy()

        # 1. 处理 employmentLength
        df_processed = self.preprocess_employment_length(df_processed)

        # 2. 提取日期特征
        df_processed = self.extract_date_features(df_processed)

        # 3. 编码 grade 和 subGrade
        df_processed = self.encode_grade_features(df_processed)

        # 4. 创建衍生特征
        df_processed = self.create_derived_features(df_processed)

        # 5. 处理缺失值（在创建衍生特征之后，避免影响统计量）
        df_processed = self.handle_missing_values(df_processed, train=True)

        # 6. 识别剩余的类别特征
        categorical_cols = []
        exclude_cols = ['id', target_col] if target_col in df_processed.columns else ['id']
        for col in df_processed.columns:
            if col not in exclude_cols and df_processed[col].dtype == 'object':
                categorical_cols.append(col)

        # 7. 编码其他类别特征
        if len(categorical_cols) > 0:
            df_processed = self.encode_categorical_features(df_processed, categorical_cols, train=True)

        # 8. 缩放数值特征
        numerical_cols = []
        exclude_cols = ['id', target_col] if target_col in df_processed.columns else ['id']
        for col in df_processed.columns:
            if col not in exclude_cols and self._is_numeric_dtype(df_processed[col].dtype):
                numerical_cols.append(col)

        if len(numerical_cols) > 0:
            df_processed = self.scale_features(df_processed, numerical_cols, train=True)

        # 9. 最终缺失值检查和清理
        final_missing = df_processed.columns[df_processed.isnull().any()].tolist()
        if len(final_missing) > 0:
            print(f"\n⚠️  最终检查: 发现 {len(final_missing)} 个特征仍包含NaN")
            for col in final_missing:
                fill_value = df_processed[col].median() if self._is_numeric_dtype(df_processed[col].dtype) else -1
                df_processed[col].fillna(fill_value, inplace=True)
                print(f"   - {col}: 使用 {'中位数' if self._is_numeric_dtype(df_processed[col].dtype) else '众数'}填充")
        else:
            print("\n✓ 最终检查: 所有特征均无缺失值")

        # 保存特征名称
        self.feature_names = [col for col in df_processed.columns if col not in ['id', target_col]]

        print("\n" + "=" * 60)
        print(f"特征工程完成!")
        print(f"最终特征数量: {len(self.feature_names)}")
        print("=" * 60)

        return df_processed

    def transform(self, df):
        """
        特征工程流程（预测模式）

        Parameters:
        -----------
        df : pd.DataFrame
            原始DataFrame

        Returns:
        --------
        df_processed : pd.DataFrame
            处理后的DataFrame
        """
        print("=" * 60)
        print("开始特征工程 (预测模式)")
        print("=" * 60)

        df_processed = df.copy()

        # 1. 处理 employmentLength
        df_processed = self.preprocess_employment_length(df_processed)

        # 2. 提取日期特征
        df_processed = self.extract_date_features(df_processed)

        # 3. 编码 grade 和 subGrade
        df_processed = self.encode_grade_features(df_processed)

        # 4. 创建衍生特征
        df_processed = self.create_derived_features(df_processed)

        # 5. 处理缺失值
        df_processed = self.handle_missing_values(df_processed, train=False)

        # 6. 识别剩余的类别特征
        categorical_cols = []
        exclude_cols = ['id']
        for col in df_processed.columns:
            if col not in exclude_cols and df_processed[col].dtype == 'object':
                categorical_cols.append(col)

        # 7. 编码其他类别特征
        if len(categorical_cols) > 0:
            df_processed = self.encode_categorical_features(df_processed, categorical_cols, train=False)

        # 8. 缩放数值特征
        numerical_cols = []
        exclude_cols = ['id']
        for col in df_processed.columns:
            if col not in exclude_cols and self._is_numeric_dtype(df_processed[col].dtype):
                numerical_cols.append(col)

        if len(numerical_cols) > 0:
            df_processed = self.scale_features(df_processed, numerical_cols, train=False)

        # 9. 最终缺失值检查和清理
        final_missing = df_processed.columns[df_processed.isnull().any()].tolist()
        if len(final_missing) > 0:
            print(f"\n⚠️  最终检查: 发现 {len(final_missing)} 个特征仍包含NaN")
            for col in final_missing:
                fill_value = self.encoders.get(f'{col}_fill')
                if fill_value is None:
                    fill_value = df_processed[col].median() if self._is_numeric_dtype(df_processed[col].dtype) else -1
                df_processed[col].fillna(fill_value, inplace=True)
                print(f"   - {col}: 使用 {'中位数' if self._is_numeric_dtype(df_processed[col].dtype) else '众数'}填充")
        else:
            print("\n✓ 最终检查: 所有特征均无缺失值")

        print("\n" + "=" * 60)
        print(f"特征工程完成!")
        print("=" * 60)

        return df_processed

    def save(self, filepath):
        """
        保存特征工程器

        Parameters:
        -----------
        filepath : str
            保存路径
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        print(f"✓ 特征工程器已保存到 {filepath}")

    @staticmethod
    def load(filepath):
        """
        加载特征工程器

        Parameters:
        -----------
        filepath : str
            加载路径

        Returns:
        --------
        fe : FeatureEngineer
            特征工程器
        """
        fe = joblib.load(filepath)
        print(f"✓ 特征工程器已从 {filepath} 加载")
        return fe


def main():
    """
    主函数
    """
    print("🚀 启动特征工程...")

    # 加载数据
    print("\n[1] 加载数据...")
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/testA.csv')
    print(f"✓ 训练集: {train.shape[0]:,} 条, {train.shape[1]} 列")
    print(f"✓ 测试集: {test.shape[0]:,} 条, {test.shape[1]} 列")

    # 初始化特征工程器
    fe = FeatureEngineer()

    # 处理训练集
    print("\n[2] 处理训练集...")
    train_processed = fe.fit_transform(train)

    # 处理测试集
    print("\n[3] 处理测试集...")
    test_processed = fe.transform(test)

    # 保存处理后的数据
    print("\n[4] 保存处理后的数据...")
    os.makedirs('processed', exist_ok=True)

    # 保存训练集特征和标签
    X_train = train_processed.drop(['id', 'isDefault'], axis=1)
    y_train = train_processed['isDefault']
    joblib.dump(X_train, 'processed/X_train.pkl')
    joblib.dump(y_train, 'processed/y_train.pkl')

    # 保存测试集特征
    X_test = test_processed.drop('id', axis=1)
    test_ids = test_processed['id']
    joblib.dump(X_test, 'processed/X_test.pkl')
    joblib.dump(test_ids, 'processed/test_ids.pkl')

    print(f"✓ 训练特征: {X_train.shape}")
    print(f"✓ 训练标签: {y_train.shape}")
    print(f"✓ 测试特征: {X_test.shape}")
    print(f"✓ 测试ID: {test_ids.shape}")

    # 保存特征工程器
    fe.save('processed/feature_engineer.pkl')

    # 保存特征名称
    joblib.dump(list(X_train.columns), 'processed/feature_names.pkl')
    print(f"✓ 特征名称: {len(X_train.columns)} 个")

    print("\n" + "=" * 60)
    print("✅ 特征工程完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()

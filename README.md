# 天池金融风险预测比赛 - 完整解决方案

## 📋 项目概述

这是一个阿里云天池学习赛项目：**金融守护者 - 金融风险预测学习赛**。任务是根据贷款申请人的信息预测其违约可能性（`isDefault`），属于二分类问题。目标是优化 **ROC-AUC** 指标。

## 🎯 项目目标

构建一个高性能的违约预测模型，在测试集上达到尽可能高的 ROC-AUC 值。

## 📊 数据说明

### 数据文件
- `data/train.csv`: 训练集，约80万条样本，47列特征
- `data/testA.csv`: 测试集A，约20万条样本，46列特征（无标签）
- `data/sample_submit.csv`: 提交样例

### 数据特征
训练集包含47列变量：
- **业务特征**: 贷款金额(loanAmnt)、期限(term)、利率(interestRate)、贷款等级(grade/subGrade)、年收入(annualIncome)、债务收入比(dti)、fico信用分数范围(ficoRangeLow/High)等
- **匿名特征**: n0-n14（共15个）
- **目标变量**: `isDefault`（1表示违约，0表示未违约）

### 类别不平衡
- **未违约(0)**: 640,390 条 (80.05%)
- **违约(1)**: 159,610 条 (19.95%)
- **不平衡比例**: ~4:1

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 运行完整流程（推荐）

```bash
python3 main.py --all
```

这将依次执行：
1. **探索性数据分析** (EDA) - 分析数据分布、缺失值、相关性
2. **特征工程** - 数据清洗、特征编码、特征生成
3. **基线模型对比** - 对比逻辑回归、随机森林、XGBoost、LightGBM
4. **模型优化** - 超参数优化、特征选择、集成学习
5. **训练和预测** - 训练最终模型、生成提交文件

### 3. 快速模式（跳过EDA和基线模型）

```bash
python3 main.py --quick
```

适合已经熟悉数据、只想快速得到结果的场景。

### 4. 分步运行

```bash
# 探索性数据分析
python3 main.py --step eda

# 特征工程
python3 main.py --step feature

# 基线模型对比
python3 main.py --step baseline

# 模型优化
python3 main.py --step optimize

# 训练和预测
python3 main.py --step train
```

### 5. 运行特定步骤组合

```bash
python3 main.py --steps feature optimize train
```

## 📁 项目结构

```
天池赛题/
├── data/                          # 原始数据
│   ├── train.csv                 # 训练数据
│   ├── testA.csv                 # 测试数据
│   └── sample_submit.csv         # 提交样例
├── plots/                         # 可视化结果（自动生成）
│   ├── target_distribution.png   # 目标变量分布
│   ├── correlation_heatmap.png   # 相关性热力图
│   └── ...                       # 更多图表
├── processed/                     # 处理后的数据（自动生成）
│   ├── X_train.pkl               # 训练特征
│   ├── y_train.pkl               # 训练标签
│   ├── X_test.pkl                # 测试特征
│   ├── test_ids.pkl              # 测试ID
│   ├── feature_engineer.pkl      # 特征工程器
│   └── feature_names.pkl         # 特征名称
├── models/                        # 模型文件（自动生成）
│   ├── best_params.pkl           # 最佳参数
│   ├── feature_importances.pkl   # 特征重要性
│   ├── ensemble_weights.pkl      # 集成权重
│   ├── lightgbm_final_model.pkl  # LightGBM模型
│   ├── xgboost_final_model.pkl   # XGBoost模型
│   ├── catboost_final_model.pkl  # CatBoost模型
│   └── final_trainer.pkl         # 训练器
├── submissions/                   # 提交文件（自动生成）
│   └── submission.csv            # 最终提交文件
├── eda.py                         # 探索性数据分析
├── feature_engineering.py         # 特征工程
├── baseline_models.py             # 基线模型对比
├── model_optimization.py          # 模型优化
├── train_and_predict.py           # 训练和预测
├── main.py                        # 主运行脚本
├── utils.py                       # 工具函数
├── requirements.txt               # 依赖包
└── README.md                      # 项目说明
```

## 📦 依赖包

```txt
pandas==1.5.3
numpy==1.24.3
scikit-learn==1.2.2
xgboost==1.7.5
lightgbm==3.3.5
catboost==1.1.1
optuna==3.1.1
matplotlib==3.7.1
seaborn==0.12.2
joblib==1.2.0
scipy==1.10.1
```

## 🎯 核心技术

### 1. 类别不平衡处理
- 设置 `scale_pos_weight=4.0`（基于数据分布）
- LightGBM 的 `is_unbalance=True` 参数
- 分层交叉验证保持类别比例

### 2. 特征工程
- **日期特征**: 提取年、月、季度、信用历史长度
- **类别特征编码**:
  - `grade`、`subGrade`: 有序编码（A=1, B=2, ..., G=7）
  - 其他类别特征: 标签编码
- **缺失值处理**:
  - 创建缺失标志特征
  - 中位数/众数填充
- **衍生特征**:
  - `ficoRangeAvg`、`ficoRangeWidth`
  - `account_activity_ratio`（账户活跃度）
  - `loan_to_income_ratio`（贷款收入比）
  - 匿名特征统计量（均值、标准差、和）

### 3. 模型选择
- **LightGBM**: 主力模型，训练快，性能好
- **XGBoost**: 对比模型
- **CatBoost**: 集成模型
- **集成策略**: 加权平均（LightGBM 0.4, XGBoost 0.3, CatBoost 0.3）

### 4. 模型优化
- **超参数优化**: 使用 Optuna 贝叶斯优化
- **特征选择**: 基于特征重要性选择
- **早停法**: 防止过拟合
- **交叉验证**: 分层5折交叉验证

## 📈 预期性能

- **基线目标**: AUC > 0.75
- **良好目标**: AUC > 0.80
- **优秀目标**: AUC > 0.85
- **顶尖目标**: AUC > 0.88

## 🎓 使用技巧

### 1. 调整超参数搜索次数
在 `model_optimization.py` 中修改 `n_trials` 参数：
```python
# LightGBM优化
lgb_best_params = optimizer.optimize_lightgbm(X_train, y_train, n_trials=50)  # 改为100以获得更好效果

# XGBoost优化
xgb_best_params = optimizer.optimize_xgboost(X_train, y_train, n_trials=30)  # 改为50
```

### 2. 调整集成权重
在 `train_and_predict.py` 中修改权重：
```python
weights = {'LightGBM': 0.5, 'XGBoost': 0.3, 'CatBoost': 0.2}  # 根据验证集表现调整
```

### 3. 使用全部数据训练
修改 `train_and_predict.py` 中的 `use_validation` 参数：
```python
train_and_predict(use_validation=False)  # 使用全部数据训练
```

### 4. 特征选择阈值
在 `model_optimization.py` 中调整特征选择阈值：
```python
selected_features = optimizer.feature_selection(X_train, y_train, threshold='mean')  # 改为'mean'保留更多特征
```

## 🔍 结果分析

运行完成后，查看以下文件：

### 1. 可视化分析
- `plots/eda_report.txt`: EDA分析报告
- `plots/baseline_report.txt`: 基线模型评估报告
- `plots/target_distribution.png`: 目标变量分布
- `plots/baseline_comparison.png`: 模型性能对比

### 2. 提交文件
- `submissions/submission.csv`: 最终提交文件，格式为：
```csv
id,isDefault
800000,0.72345
800001,0.12345
...
```

### 3. 模型性能
控制台输出中包含：
- 各模型的训练集/验证集AUC
- 集成模型的最终AUC
- 特征重要性排名

## 🚀 进阶优化

### 1. 特征工程进阶
- **时序特征**: 分析 issueDate 的月度/季度趋势
- **分箱离散化**: 对连续特征进行分箱
- **聚类特征**: 对匿名特征进行K-Means聚类

### 2. 模型优化进阶
- **学习率调度**: 动态调整学习率
- **模型蒸馏**: 使用复杂模型指导简单模型训练
- **Blending**: 使用留出验证集进行模型融合

### 3. 集成学习进阶
- **Stacking**: 使用逻辑回归作为元学习器
- **动态权重**: 根据模型在不同样本上的表现动态调整权重

## 📝 注意事项

1. **内存管理**: 数据集较大（训练集166MB，测试集41MB），代码已优化内存使用
2. **运行时间**:
   - 完整流程约需2-3小时（取决于硬件）
   - 快速模式约需1-2小时
   - 超参数优化是最耗时的部分
3. **GPU加速**: 如果有GPU，可以安装GPU版本的XGBoost和LightGBM
4. **多次提交**: 建议保存多个版本的提交文件进行对比

## 📞 问题反馈

如遇到问题，请检查：
1. 数据文件路径是否正确
2. 依赖包是否全部安装
3. 内存是否充足（建议至少8GB）
4. 查看控制台输出的详细错误信息

## 📚 学习资源

- [LightGBM 官方文档](https://lightgbm.readthedocs.io/)
- [XGBoost 官方文档](https://xgboost.readthedocs.io/)
- [Optuna 官方文档](https://optuna.readthedocs.io/)
- [Scikit-learn 官方文档](https://scikit-learn.org/)

## 🎉 祝你好运！

希望这个解决方案能帮助你在天池比赛中取得好成绩！记得根据实际情况调整参数和策略。

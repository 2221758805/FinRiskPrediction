"""
🔍 训练最终模型并生成预测模块

【功能说明】
本模块负责使用优化后的超参数训练最终的生产级模型，并生成测试集的预测结果。
支持多模型集成策略，结合LightGBM、XGBoost和CatBoost的优势，生成高质量的预测概率。
该模块是整个机器学习流程的最终输出阶段，直接产生比赛提交文件。

【对模型训练的影响】
- 生产级训练：使用完整的训练数据和最优参数进行最终训练
- 集成策略：通过加权集成多个模型的预测结果，提升稳定性和准确性
- 早停机制：在验证集上监控性能，防止过拟合
- 结果可追溯：保存所有训练好的模型和预测结果，确保可重现性
- 提交格式标准化：严格按照比赛要求生成提交文件

【使用场景和注意事项】
- 必须在模型优化完成后执行，依赖优化阶段产生的最佳参数和集成权重
- 内存管理：大型数据集训练需要充足的内存资源
- 验证策略：可选择是否使用验证集进行早停
- 模型持久化：所有训练好的模型都会被保存，便于后续部署或分析
- 预测质量监控：提供详细的预测统计信息，帮助理解模型行为
"""
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class FinalTrainer:
    """
    最终训练器类
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.weights = None

    def load_best_params(self):
        """
        加载最佳参数

        Returns:
        --------
        best_params : dict
            最佳参数
        """
        params_path = 'models/best_params.pkl'
        if os.path.exists(params_path):
            best_params = joblib.load(params_path)
            print(f"✓ 加载最佳参数: {params_path}")
            return best_params
        else:
            print("⚠ 未找到最佳参数文件，使用默认参数")
            return {}

    def load_ensemble_weights(self):
        """
        加载集成权重

        Returns:
        --------
        weights : dict
            集成权重
        """
        weights_path = 'models/ensemble_weights.pkl'
        if os.path.exists(weights_path):
            weights = joblib.load(weights_path)
            print(f"✓ 加载集成权重: {weights_path}")
            return weights
        else:
            print("⚠ 未找到集成权重文件，使用默认权重")
            return {'LightGBM': 0.4, 'XGBoost': 0.3, 'CatBoost': 0.3}

    def train_lightgbm(self, X_train, y_train, X_val=None, y_val=None):
        """
        🔍 训练LightGBM模型

        【功能说明】
        使用优化后的超参数训练最终的LightGBM模型，支持验证集早停机制。
        该函数会自动加载之前保存的最佳参数，如果不存在则使用合理的默认参数。
        训练完成后会评估模型在训练集和验证集上的性能，并保存训练好的模型。

        【参数详解】
        -----------
        X_train : array-like, 必需
            训练特征

            为什么使用: 提供模型训练所需的特征数据

            影响分析:
            - 对训练速度: 特征维度和样本数量直接影响训练时间
            - 对模型准确性: 高质量的特征工程是模型性能的基础
            - 对内存占用: 大型特征矩阵需要充足的内存资源
            - 其他影响: 特征的相关性和冗余性会影响模型的稳定性和泛化能力

        y_train : array-like, 必需
            训练标签

            为什么使用: 提供监督学习所需的标签信息

            影响分析:
            - 对模型学习: 标签质量直接决定模型的学习效果
            - 对类别不平衡: 不平衡程度会影响模型对少数类的识别能力
            - 对业务价值: 标签的准确性和完整性决定了模型的实际应用价值

        X_val : array-like, 可选
            验证特征

            为什么使用: 提供验证数据，用于早停机制和性能监控

            影响分析:
            - 对过拟合控制: 通过验证集性能监控防止过拟合
            - 对训练效率: 早停机制可以节省不必要的训练时间
            - 对模型选择: 验证集性能用于比较不同模型或参数的效果

        y_val : array-like, 可选
            验证标签

            为什么使用: 提供验证集的真实标签，用于性能评估

            影响分析:
            - 对早停决策: 验证集AUC用于决定是否继续训练
            - 对性能评估: 提供模型在未见数据上的性能估计
            - 对超参数调优: 验证集性能指导超参数的选择

        【返回值】
        --------
        model : LGBMClassifier
            训练好的模型

            影响: 可用于后续的预测、集成或保存

        【关键检查点】
        -----------
        1. 最佳参数加载：尝试加载之前优化得到的最佳参数
        2. 默认参数回退：如果没有最佳参数，使用合理的默认配置
        3. 类别权重计算：根据训练数据的类别分布计算scale_pos_weight
        4. 早停机制：如果提供验证集，启用early_stopping_rounds=50
        5. 性能评估：计算并打印训练集和验证集的AUC

        【对模型训练的影响】
        -----------------
        - 生产级训练：使用完整的训练数据和最优参数进行最终训练
        - 过拟合控制：通过早停机制防止模型过拟合
        - 性能监控：实时监控训练和验证性能，确保训练质量
        - 模型持久化：训练好的模型会被保存，便于后续使用
        - 可重现性：固定随机种子确保结果可重现
        """
        print("\n" + "=" * 60)
        print("训练 LightGBM 模型")
        print("=" * 60)

        # 加载最佳参数
        best_params = self.load_best_params()
        lgb_params = best_params.get('lightgbm', {})

        if not lgb_params:
            # 使用默认参数
            pos_count = (y_train == 1).sum()
            neg_count = (y_train == 0).sum()
            scale_pos_weight = neg_count / pos_count

            lgb_params = {
                'objective': 'binary',
                'metric': 'auc',
                'boosting_type': 'gbdt',
                'num_leaves': 64,
                'max_depth': 8,
                'learning_rate': 0.05,
                'n_estimators': 500,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'min_child_samples': 20,
                'reg_alpha': 1,
                'reg_lambda': 1,
                'is_unbalance': True,
                'random_state': self.random_state,
                'verbosity': -1
            }

        print("使用参数:")
        for k, v in lgb_params.items():
            print(f"  {k}: {v}")

        # 训练
        model = lgb.LGBMClassifier(**lgb_params)

        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=50,
                verbose=50
            )
        else:
            model.fit(X_train, y_train, verbose=50)

        # 评估
        y_pred_proba_train = model.predict_proba(X_train)[:, 1]
        train_auc = roc_auc_score(y_train, y_pred_proba_train)
        print(f"\n✓ 训练集 AUC: {train_auc:.4f}")

        if X_val is not None and y_val is not None:
            y_pred_proba_val = model.predict_proba(X_val)[:, 1]
            val_auc = roc_auc_score(y_val, y_pred_proba_val)
            print(f"✓ 验证集 AUC: {val_auc:.4f}")

        self.models['LightGBM'] = model
        return model

    def train_xgboost(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练XGBoost模型

        Parameters:
        -----------
        X_train : array-like
            训练特征
        y_train : array-like
            训练标签
        X_val : array-like, optional
            验证特征
        y_val : array-like, optional
            验证标签

        Returns:
        --------
        model : XGBClassifier
            训练好的模型
        """
        print("\n" + "=" * 60)
        print("训练 XGBoost 模型")
        print("=" * 60)

        # 加载最佳参数
        best_params = self.load_best_params()
        xgb_params = best_params.get('xgboost', {})

        if not xgb_params:
            # 使用默认参数
            pos_count = (y_train == 1).sum()
            neg_count = (y_train == 0).sum()
            scale_pos_weight = neg_count / pos_count

            xgb_params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'max_depth': 6,
                'learning_rate': 0.05,
                'n_estimators': 500,
                'subsample': 0.8,
                'colsample_bytree': 0.8,
                'gamma': 0.1,
                'min_child_weight': 3,
                'reg_alpha': 1,
                'reg_lambda': 1,
                'scale_pos_weight': scale_pos_weight,
                'random_state': self.random_state,
                'use_label_encoder': False,
                'verbosity': 0
            }

        print("使用参数:")
        for k, v in xgb_params.items():
            print(f"  {k}: {v}")

        # 训练
        model = xgb.XGBClassifier(**xgb_params)

        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                early_stopping_rounds=50,
                verbose=50
            )
        else:
            model.fit(X_train, y_train, verbose=50)

        # 评估
        y_pred_proba_train = model.predict_proba(X_train)[:, 1]
        train_auc = roc_auc_score(y_train, y_pred_proba_train)
        print(f"\n✓ 训练集 AUC: {train_auc:.4f}")

        if X_val is not None and y_val is not None:
            y_pred_proba_val = model.predict_proba(X_val)[:, 1]
            val_auc = roc_auc_score(y_val, y_pred_proba_val)
            print(f"✓ 验证集 AUC: {val_auc:.4f}")

        self.models['XGBoost'] = model
        return model

    def train_catboost(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练CatBoost模型

        Parameters:
        -----------
        X_train : array-like
            训练特征
        y_train : array-like
            训练标签
        X_val : array-like, optional
            验证特征
        y_val : array-like, optional
            验证标签

        Returns:
        --------
        model : CatBoostClassifier
            训练好的模型
        """
        print("\n" + "=" * 60)
        print("训练 CatBoost 模型")
        print("=" * 60)

        cat_params = {
            'iterations': 500,
            'learning_rate': 0.05,
            'depth': 8,
            'loss_function': 'Logloss',
            'eval_metric': 'AUC',
            'random_state': self.random_state,
            'verbose': 50
        }

        print("使用参数:")
        for k, v in cat_params.items():
            print(f"  {k}: {v}")

        # 训练
        model = CatBoostClassifier(**cat_params)

        if X_val is not None and y_val is not None:
            model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=50,
                verbose=50
            )
        else:
            model.fit(X_train, y_train, verbose=50)

        # 评估
        y_pred_proba_train = model.predict_proba(X_train)[:, 1]
        train_auc = roc_auc_score(y_train, y_pred_proba_train)
        print(f"\n✓ 训练集 AUC: {train_auc:.4f}")

        if X_val is not None and y_val is not None:
            y_pred_proba_val = model.predict_proba(X_val)[:, 1]
            val_auc = roc_auc_score(y_val, y_pred_proba_val)
            print(f"✓ 验证集 AUC: {val_auc:.4f}")

        self.models['CatBoost'] = model
        return model

    def ensemble_predict(self, X_test, weights=None):
        """
        集成预测

        Parameters:
        -----------
        X_test : array-like
            测试特征
        weights : dict, optional
            模型权重

        Returns:
        --------
        ensemble_pred : array
            集成预测结果
        """
        print("\n" + "=" * 60)
        print("集成预测")
        print("=" * 60)

        if weights is None:
            weights = self.load_ensemble_weights()

        print("使用权重:")
        for name, weight in weights.items():
            print(f"  {name}: {weight:.2f}")

        ensemble_pred = np.zeros(len(X_test))

        for name, model in self.models.items():
            if name in weights:
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                ensemble_pred += weights[name] * y_pred_proba
                print(f"✓ {name} 预测完成")

        return ensemble_pred

    def save_models(self, output_dir='models'):
        """
        保存所有模型

        Parameters:
        -----------
        output_dir : str
            输出目录
        """
        os.makedirs(output_dir, exist_ok=True)

        for name, model in self.models.items():
            filepath = os.path.join(output_dir, f'{name.lower()}_final_model.pkl')
            joblib.dump(model, filepath)
            print(f"✓ {name} 模型已保存到 {filepath}")

        # 保存训练器
        trainer_path = os.path.join(output_dir, 'final_trainer.pkl')
        joblib.dump(self, trainer_path)
        print(f"✓ 训练器已保存到 {trainer_path}")


def train_and_predict(use_validation=True, save_submission=True):
    """
    训练和预测主流程

    Parameters:
    -----------
    use_validation : bool, default=True
        是否使用验证集
    save_submission : bool, default=True
        是否保存提交文件
    """
    print("🚀 启动最终训练和预测...")

    # 加载数据
    print("\n[1] 加载处理后的数据...")
    X_train = joblib.load('processed/X_train.pkl')
    y_train = joblib.load('processed/y_train.pkl')
    X_test = joblib.load('processed/X_test.pkl')
    test_ids = joblib.load('processed/test_ids.pkl')

    print(f"✓ 训练特征: {X_train.shape}")
    print(f"✓ 训练标签: {y_train.shape}")
    print(f"✓ 测试特征: {X_test.shape}")
    print(f"✓ 测试ID: {test_ids.shape}")

    # 数据分割（可选）
    if use_validation:
        from sklearn.model_selection import train_test_split
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train, random_state=42
        )
        print(f"\n[2] 数据分割:")
        print(f"  训练集: {X_train_split.shape}")
        print(f"  验证集: {X_val.shape}")
    else:
        X_train_split, y_train_split = X_train, y_train
        X_val, y_val = None, None
        print(f"\n[2] 使用全量数据训练")

    # 初始化训练器
    trainer = FinalTrainer(random_state=42)

    # 训练模型
    print("\n[3] 训练模型...")
    trainer.train_lightgbm(X_train_split, y_train_split, X_val, y_val)
    trainer.train_xgboost(X_train_split, y_train_split, X_val, y_val)
    trainer.train_catboost(X_train_split, y_train_split, X_val, y_val)

    # 集成预测
    print("\n[4] 集成预测...")
    ensemble_pred = trainer.ensemble_predict(X_test)

    # 保存提交文件
    if save_submission:
        print("\n[5] 保存提交文件...")
        os.makedirs('submissions', exist_ok=True)

        submission_path = os.path.join('submissions', 'submission.csv')
        submission = pd.DataFrame({
            'id': test_ids,
            'isDefault': ensemble_pred
        })
        submission.to_csv(submission_path, index=False)

        print(f"✓ 提交文件已保存到 {submission_path}")
        print(f"✓ 预测范围: [{ensemble_pred.min():.4f}, {ensemble_pred.max():.4f}]")
        print(f"✓ 平均预测概率: {ensemble_pred.mean():.4f}")

        # 显示预测统计
        print("\n预测统计:")
        print(f"  低于0.3的样本: {(ensemble_pred < 0.3).sum()} ({(ensemble_pred < 0.3).mean():.2%})")
        print(f"  0.3-0.7的样本: {((ensemble_pred >= 0.3) & (ensemble_pred <= 0.7)).sum()} ({((ensemble_pred >= 0.3) & (ensemble_pred <= 0.7)).mean():.2%})")
        print(f"  高于0.7的样本: {(ensemble_pred > 0.7).sum()} ({(ensemble_pred > 0.7).mean():.2%})")

    # 保存模型
    print("\n[6] 保存模型...")
    trainer.save_models()

    print("\n" + "=" * 60)
    print("✅ 训练和预测完成!")
    print("=" * 60)

    return ensemble_pred


if __name__ == '__main__':
    train_and_predict(use_validation=True, save_submission=True)

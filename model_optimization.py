"""
🔍 模型优化模块

【功能说明】
本模块负责金融风险预测模型的高级优化，包括超参数调优、特征选择和模型集成。
使用Optuna进行贝叶斯优化，自动寻找最佳超参数组合；通过特征重要性进行特征选择；
实现多模型集成策略，进一步提升预测性能。

【对模型训练的影响】
- 性能最大化：通过系统性的超参数优化，充分发挥模型潜力
- 特征精简：基于模型重要性进行特征选择，减少过拟合风险
- 集成增益：通过多模型集成，提升模型稳定性和泛化能力
- 计算效率：优化后的模型在保持高性能的同时，可能具有更少的参数或更快的推理速度
- 鲁棒性提升：集成多个不同类型的模型，降低单一模型的偏差风险

【关键参数说明】
-----------
模型参数分为以下几类：

1. 任务相关参数
   - objective: 定义任务类型（二分类：binary/binary:logistic）
   - metric/eval_metric: 评估指标（AUC - Area Under Curve，越大越好）
   - is_unbalance/scale_pos_weight: 处理类别不平衡，自动调整权重

2. 树结构参数（控制模型复杂度）
   - num_leaves: 叶子数量，值越大模型越复杂
   - max_depth/depth: 树的最大深度，防止过拟合
   - min_child_samples/min_child_weight: 叶子节点最小样本数/权重

3. 学习参数（控制训练过程）
   - learning_rate: 学习率，控制每次迭代的步长，越小越精确但训练越慢
   - n_estimators/iterations: 树的数量，迭代次数，越大性能越好但训练时间越长

4. 采样参数（防止过拟合）
   - subsample: 行采样比例，每次迭代随机选择样本的比例
   - colsample_bytree: 列采样比例，每次迭代随机选择特征的比例

5. 正则化参数（防止过拟合）
   - reg_alpha: L1正则化系数，对模型复杂度进行惩罚
   - reg_lambda: L2正则化系数，对权重进行惩罚，使模型更平滑
   - gamma: 最小损失减少（XGBoost特有）

6. 其他参数
   - random_state: 随机种子，确保结果可重现
   - verbosity: 日志级别，控制输出信息量
   - use_label_encoder: 是否使用标签编码器

【使用场景和注意事项】
- 必须在基线模型评估后执行，基于基线结果确定优化方向
- 计算资源密集：超参数优化需要大量计算资源和时间
- 过拟合风险：需要合理设置验证策略，避免在验证集上过拟合
- 结果保存：所有优化结果（最佳参数、特征重要性、集成权重）都会被保存
- 可重现性：设置随机种子确保结果可重现
"""
import pandas as pd
import numpy as np
import optuna
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import SelectFromModel
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class ModelOptimizer:
    """
    模型优化类
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.best_params = {}
        self.feature_importances = {}

    def optimize_lightgbm(self, X, y, n_trials=50):
        """
        🔍 使用Optuna优化LightGBM超参数

        【功能说明】
        采用贝叶斯优化方法（通过Optuna库）自动搜索LightGBM的最佳超参数组合。
        通过分层K折交叉验证评估每个参数组合的性能，以AUC作为优化目标，
        在计算资源和性能之间找到最佳平衡点。

        【参数详解】
        -----------
        X : array-like, 必需
            特征矩阵

            为什么使用: 提供训练数据的特征表示，用于模型训练和验证

            影响分析:
            - 对优化速度: 特征维度和样本数量直接影响每次试验的耗时
            - 对优化效果: 高质量的特征工程能提升超参数优化的效果
            - 对内存占用: 大型特征矩阵会增加内存使用
            - 其他影响: 特征的质量和相关性决定了模型性能的上限

        y : array-like, 必需
            标签

            为什么使用: 提供真实标签，用于模型训练和性能评估

            影响分析:
            - 对优化目标: 直接决定AUC等评估指标的计算
            - 对类别不平衡: 不平衡程度会影响最优参数的选择
            - 对业务意义: 标签质量直接关系到模型的实际应用价值

        n_trials : int, 默认=50
            试验次数

            为什么使用: 控制超参数搜索的广度和深度，平衡计算成本和优化效果

            影响分析:
            - 对训练速度: 试验次数越多，总耗时越长（线性关系）
            - 对模型准确性: 更多试验通常能找到更好的参数，但存在收益递减
            - 对计算资源: 每次试验都需要完整的交叉验证，资源消耗较大
            - 其他影响: 建议根据可用计算资源和时间预算调整此参数

        【返回值】
        --------
        best_params : dict
            最佳参数

            影响: 为最终模型训练提供最优的超参数配置

        【关键检查点】
        -----------
        1. 参数空间定义：包括num_leaves、max_depth、learning_rate等关键参数
        2. 交叉验证设置：使用5折分层交叉验证确保评估可靠性
        3. 优化目标：以AUC最大化为目标进行贝叶斯优化
        4. 结果保存：将最佳参数存储在self.best_params中

        【对模型训练的影响】
        -----------------
        - 性能提升：通过系统性超参数优化，显著提升模型性能
        - 自动化：减少手动调参的工作量和主观性
        - 资源效率：贝叶斯优化比网格搜索更高效地探索参数空间
        - 可重现性：固定随机种子确保结果可重现
        """
        print("=" * 60)
        print(f"开始优化 LightGBM (n_trials={n_trials})")
        print("=" * 60)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)

        def objective(trial):
            params = {
                'objective': 'binary',  # 二分类任务
                'metric': 'auc',  # 评估指标：AUC（Area Under Curve），越大越好
                'verbosity': -1,  # 日志级别：-1表示不输出日志信息，提高训练速度
                'random_state': self.random_state,  # 随机种子：确保结果可重现
                'boosting_type': 'gbdt',  # 提升类型：Gradient Boosting Decision Tree（梯度提升决策树）

                # 树结构相关参数
                'num_leaves': trial.suggest_int('num_leaves', 31, 100),  # 叶子数量：控制树的复杂度，值越大模型越复杂，但可能过拟合
                'max_depth': trial.suggest_int('max_depth', 5, 15),  # 树的最大深度：控制树的深度，防止过拟合

                # 学习率和迭代次数
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),  # 学习率：控制每次迭代更新的步长，越小越精确但训练越慢
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),  # 树的数量：迭代次数，值越大模型性能越好但训练时间越长

                # 采样参数（用于防止过拟合）
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),  # 行采样比例：每次迭代随机选择训练样本的比例，小于1可防止过拟合
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),  # 列采样比例：每次迭代随机选择特征的比例，小于1可防止过拟合
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),  # 叶子节点最小样本数：防止模型学习到过细的规则，起到正则化作用

                # 正则化参数（用于防止过拟合）
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),  # L1正则化系数：对模型复杂度进行惩罚，越大正则化越强
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),  # L2正则化系数：对权重进行惩罚，越大模型越平滑

                'is_unbalance': True  # 处理类别不平衡：自动调整权重，使少数类（违约样本）获得更高权重
            }

            cv_scores = []
            for train_idx, val_idx in skf.split(X, y):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                model = lgb.LGBMClassifier(**params)
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)])

                y_pred_proba = model.predict_proba(X_val)[:, 1]
                auc = roc_auc_score(y_val, y_pred_proba)
                cv_scores.append(auc)

            return np.mean(cv_scores)

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)

        print("\n" + "=" * 60)
        print("LightGBM 优化完成!")
        print("=" * 60)
        print(f"最佳 AUC: {study.best_value:.4f}")
        print(f"最佳参数: {study.best_params}")

        self.best_params['lightgbm'] = study.best_params
        return study.best_params

    def optimize_xgboost(self, X, y, n_trials=30):
        """
        使用Optuna优化XGBoost超参数

        Parameters:
        -----------
        X : array-like
            特征矩阵
        y : array-like
            标签
        n_trials : int, default=30
            试验次数

        Returns:
        --------
        best_params : dict
            最佳参数
        """
        print("\n" + "=" * 60)
        print(f"开始优化 XGBoost (n_trials={n_trials})")
        print("=" * 60)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)

        def objective(trial):
            pos_count = (y == 1).sum()
            neg_count = (y == 0).sum()
            scale_pos_weight = neg_count / pos_count  # 正负样本权重比：处理类别不平衡，使模型更关注少数类

            params = {
                'objective': 'binary:logistic',  # 二分类任务：使用logistic回归
                'eval_metric': 'auc',  # 评估指标：AUC（Area Under Curve）
                'random_state': self.random_state,  # 随机种子：确保结果可重现
                'use_label_encoder': False,  # 不使用标签编码器：避免警告信息
                'verbosity': 0,  # 静默模式：不输出训练日志

                # 树结构参数
                'max_depth': trial.suggest_int('max_depth', 3, 10),  # 树的最大深度：控制树的复杂度，防止过拟合
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),  # 学习率：控制每次迭代的步长，越小越精确但越慢
                'n_estimators': trial.suggest_int('n_estimators', 100, 400),  # 树的数量：迭代次数，值越大性能越好但训练时间越长

                # 采样参数（防止过拟合）
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),  # 行采样比例：每次迭代随机选择样本的比例，小于1可防止过拟合
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),  # 列采样比例：每次迭代随机选择特征的比例

                # 正则化参数
                'gamma': trial.suggest_float('gamma', 0, 0.5),  # 最小损失减少：分裂叶子节点所需的最小损失减少值，越大越保守
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),  # 叶子节点最小权重：防止模型学习到过细的规则
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),  # L1正则化：对模型复杂度进行惩罚
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),  # L2正则化：对权重进行惩罚，使模型更平滑

                'scale_pos_weight': scale_pos_weight  # 正负样本权重比：自动调整类别权重，处理不平衡数据
            }

            cv_scores = []
            for train_idx, val_idx in skf.split(X, y):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                model = xgb.XGBClassifier(**params)
                model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=0)

                y_pred_proba = model.predict_proba(X_val)[:, 1]
                auc = roc_auc_score(y_val, y_pred_proba)
                cv_scores.append(auc)

            return np.mean(cv_scores)

        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)

        print("\n" + "=" * 60)
        print("XGBoost 优化完成!")
        print("=" * 60)
        print(f"最佳 AUC: {study.best_value:.4f}")
        print(f"最佳参数: {study.best_params}")

        self.best_params['xgboost'] = study.best_params
        return study.best_params

    def train_ensemble(self, X, y, weights=None):
        """
        训练集成模型

        Parameters:
        -----------
        X : array-like
            特征矩阵
        y : array-like
            标签
        weights : dict, optional
            模型权重

        Returns:
        --------
        ensemble_preds : array
            集成预测结果
        models : dict
            训练好的模型
        """
        print("\n" + "=" * 60)
        print("训练集成模型")
        print("=" * 60)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)

        # 使用优化后的参数
        lgb_params = self.best_params.get('lightgbm', {
            'objective': 'binary',  # 二分类任务
            'metric': 'auc',  # 评估指标：AUC
            'num_leaves': 64,  # 叶子数量：控制树的复杂度
            'max_depth': 8,  # 树的最大深度
            'learning_rate': 0.05,  # 学习率：控制训练步长
            'n_estimators': 200,  # 树的数量：迭代次数
            'subsample': 0.8,  # 行采样比例
            'colsample_bytree': 0.8,  # 列采样比例
            'is_unbalance': True,  # 处理类别不平衡
            'random_state': self.random_state  # 随机种子
        })

        xgb_params = self.best_params.get('xgboost', {
            'objective': 'binary:logistic',  # 二分类任务
            'eval_metric': 'auc',  # 评估指标：AUC
            'max_depth': 6,  # 树的最大深度
            'learning_rate': 0.1,  # 学习率
            'n_estimators': 200,  # 树的数量
            'subsample': 0.8,  # 行采样比例
            'colsample_bytree': 0.8,  # 列采样比例
            'random_state': self.random_state,  # 随机种子
            'use_label_encoder': False,  # 不使用标签编码器
            'verbosity': 0  # 静默模式
        })

        cat_params = {
            'iterations': 200,  # 迭代次数
            'learning_rate': 0.05,  # 学习率
            'depth': 8,  # 树的深度
            'loss_function': 'Logloss',  # 损失函数：对数损失
            'eval_metric': 'AUC',  # 评估指标：AUC
            'random_state': self.random_state,  # 随机种子
            'verbose': False  # 不输出日志
        }

        # 训练模型
        models = {}
        oof_preds = {}

        for name, params in [('LightGBM', lgb_params), ('XGBoost', xgb_params), ('CatBoost', cat_params)]:
            print(f"\n训练 {name}...")

            oof_pred = np.zeros(len(y))
            model_list = []

            for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
                y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

                if name == 'LightGBM':
                    model = lgb.LGBMClassifier(**params)
                elif name == 'XGBoost':
                    model = xgb.XGBClassifier(**params)
                elif name == 'CatBoost':
                    model = CatBoostClassifier(**params)

                model.fit(X_train, y_train)
                model_list.append(model)

                y_pred_proba = model.predict_proba(X_val)[:, 1]
                oof_pred[val_idx] = y_pred_proba

                auc = roc_auc_score(y_val, y_pred_proba)
                print(f"  Fold {fold + 1}: AUC = {auc:.4f}")

            mean_auc = roc_auc_score(y, oof_pred)
            print(f"  平均 AUC: {mean_auc:.4f}")

            oof_preds[name] = oof_pred
            models[name] = model_list

        # 集成预测
        if weights is None:
            weights = {'LightGBM': 0.4, 'XGBoost': 0.3, 'CatBoost': 0.3}

        ensemble_pred = np.zeros(len(y))
        for name, weight in weights.items():
            ensemble_pred += weight * oof_preds[name]  # 使用当前模型的权重进行加权融合

        ensemble_auc = roc_auc_score(y, ensemble_pred)
        print(f"\n✓ 集成模型 AUC: {ensemble_auc:.4f}")

        self.ensemble_models = models
        self.ensemble_weights = weights

        return ensemble_pred, models

    def feature_selection(self, X, y, model_name='lightgbm', threshold='median'):
        """
        基于模型的特征选择

        Parameters:
        -----------
        X : array-like
            特征矩阵
        y : array-like
            标签
        model_name : str, default='lightgbm'
            使用的模型
        threshold : str, default='median'
            特征选择阈值

        Returns:
        --------
        selected_features : list
            选择的特征
        """
        print("\n" + "=" * 60)
        print("特征选择")
        print("=" * 60)

        # 使用优化后的模型
        if model_name == 'lightgbm':
            params = self.best_params.get('lightgbm', {
                'objective': 'binary',  # 二分类任务
                'metric': 'auc',  # 评估指标：AUC
                'num_leaves': 64,  # 叶子数量
                'max_depth': 8,  # 树的最大深度
                'learning_rate': 0.05,  # 学习率
                'n_estimators': 200,  # 树的数量
                'is_unbalance': True,  # 处理类别不平衡
                'random_state': self.random_state  # 随机种子
            })
            model = lgb.LGBMClassifier(**params)
        elif model_name == 'xgboost':
            params = self.best_params.get('xgboost', {
                'objective': 'binary:logistic',  # 二分类任务
                'eval_metric': 'auc',  # 评估指标：AUC
                'max_depth': 6,  # 树的最大深度
                'learning_rate': 0.1,  # 学习率
                'n_estimators': 200,  # 树的数量
                'random_state': self.random_state,  # 随机种子
                'use_label_encoder': False  # 不使用标签编码器
            })
            model = xgb.XGBClassifier(**params)
        else:
            model = lgb.LGBMClassifier(random_state=self.random_state)

        # 训练模型
        model.fit(X, y)

        # 获取特征重要性
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_[0])
        else:
            importances = np.ones(X.shape[1])

        self.feature_importances[model_name] = dict(zip(X.columns, importances))

        # 特征选择
        selector = SelectFromModel(model, threshold=threshold, prefit=True)
        selected_mask = selector.get_support()  # 获取被选中的特征掩码
        selected_features = X.columns[selected_mask].tolist()  # 获取选中的特征名列表

        print(f"原始特征数量: {X.shape[1]}")
        print(f"选择后特征数量: {len(selected_features)}")
        print(f"保留比例: {len(selected_features) / X.shape[1]:.2%}")

        return selected_features

    def save_results(self, output_dir='models'):
        """
        保存优化结果

        Parameters:
        -----------
        output_dir : str
            输出目录
        """
        os.makedirs(output_dir, exist_ok=True)

        # 保存最佳参数
        if self.best_params:
            joblib.dump(self.best_params, os.path.join(output_dir, 'best_params.pkl'))
            print(f"✓ 最佳参数已保存到 {output_dir}/best_params.pkl")

        # 保存特征重要性
        if self.feature_importances:
            joblib.dump(self.feature_importances, os.path.join(output_dir, 'feature_importances.pkl'))
            print(f"✓ 特征重要性已保存到 {output_dir}/feature_importances.pkl")

        # 保存集成模型权重
        if hasattr(self, 'ensemble_weights'):
            joblib.dump(self.ensemble_weights, os.path.join(output_dir, 'ensemble_weights.pkl'))
            print(f"✓ 集成权重已保存到 {output_dir}/ensemble_weights.pkl")


def main():
    """
    主函数
    """
    print("🚀 启动模型优化...")

    # 加载数据
    print("\n[1] 加载处理后的数据...")
    X_train = joblib.load('processed/X_train.pkl')
    y_train = joblib.load('processed/y_train.pkl')

    print(f"✓ 训练特征: {X_train.shape}")
    print(f"✓ 训练标签: {y_train.shape}")

    # 初始化优化器
    optimizer = ModelOptimizer(random_state=42)

    # 1. 优化LightGBM
    print("\n[2] 优化LightGBM...")
    lgb_best_params = optimizer.optimize_lightgbm(X_train, y_train, n_trials=30)

    # 2. 优化XGBoost
    print("\n[3] 优化XGBoost...")
    xgb_best_params = optimizer.optimize_xgboost(X_train, y_train, n_trials=20)

    # 3. 特征选择
    print("\n[4] 特征选择...")
    selected_features = optimizer.feature_selection(X_train, y_train, model_name='lightgbm', threshold='median')
    print(f"✓ 选择的特征: {selected_features[:10]}... (共 {len(selected_features)} 个)")

    # 4. 训练集成模型（返回OOF预测和模型列表，保存在optimizer中）
    print("\n[5] 训练集成模型...")
    _, _ = optimizer.train_ensemble(X_train, y_train)  # 使用下划线表示这些返回值暂时未使用

    # 5. 保存结果
    print("\n[6] 保存优化结果...")
    optimizer.save_results()

    print("\n" + "=" * 60)
    print("✅ 模型优化完成!")
    print("=" * 60)

    # 打印最佳参数
    print("\n[7] 最佳参数:")
    print("LightGBM:")
    for k, v in lgb_best_params.items():
        print(f"  {k}: {v}")

    print("\nXGBoost:")
    for k, v in xgb_best_params.items():
        print(f"  {k}: {v}")


if __name__ == '__main__':
    main()

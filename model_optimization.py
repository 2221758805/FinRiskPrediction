"""
模型优化
超参数优化、特征选择、模型集成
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
        使用Optuna优化LightGBM超参数

        Parameters:
        -----------
        X : array-like
            特征矩阵
        y : array-like
            标签
        n_trials : int, default=50
            试验次数

        Returns:
        --------
        best_params : dict
            最佳参数
        """
        print("=" * 60)
        print(f"开始优化 LightGBM (n_trials={n_trials})")
        print("=" * 60)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)

        def objective(trial):
            params = {
                'objective': 'binary',
                'metric': 'auc',
                'verbosity': -1,
                'random_state': self.random_state,
                'boosting_type': 'gbdt',
                'num_leaves': trial.suggest_int('num_leaves', 31, 100),
                'max_depth': trial.suggest_int('max_depth', 5, 15),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'min_child_samples': trial.suggest_int('min_child_samples', 10, 50),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                'is_unbalance': True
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
            scale_pos_weight = neg_count / pos_count

            params = {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'random_state': self.random_state,
                'use_label_encoder': False,
                'verbosity': 0,
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
                'n_estimators': trial.suggest_int('n_estimators', 100, 400),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'gamma': trial.suggest_float('gamma', 0, 0.5),
                'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
                'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
                'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
                'scale_pos_weight': scale_pos_weight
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
            'objective': 'binary',
            'metric': 'auc',
            'num_leaves': 64,
            'max_depth': 8,
            'learning_rate': 0.05,
            'n_estimators': 200,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'is_unbalance': True,
            'random_state': self.random_state
        })

        xgb_params = self.best_params.get('xgboost', {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 200,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'random_state': self.random_state,
            'use_label_encoder': False,
            'verbosity': 0
        })

        cat_params = {
            'iterations': 200,
            'learning_rate': 0.05,
            'depth': 8,
            'loss_function': 'Logloss',
            'eval_metric': 'AUC',
            'random_state': self.random_state,
            'verbose': False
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
            ensemble_pred += weights[name] * oof_preds[name]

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
                'objective': 'binary',
                'metric': 'auc',
                'num_leaves': 64,
                'max_depth': 8,
                'learning_rate': 0.05,
                'n_estimators': 200,
                'is_unbalance': True,
                'random_state': self.random_state
            })
            model = lgb.LGBMClassifier(**params)
        elif model_name == 'xgboost':
            params = self.best_params.get('xgboost', {
                'objective': 'binary:logistic',
                'eval_metric': 'auc',
                'max_depth': 6,
                'learning_rate': 0.1,
                'n_estimators': 200,
                'random_state': self.random_state,
                'use_label_encoder': False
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
        X_selected = selector.transform(X)

        selected_mask = selector.get_support()
        selected_features = X.columns[selected_mask].tolist()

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

    # 4. 训练集成模型
    print("\n[5] 训练集成模型...")
    ensemble_pred, ensemble_models = optimizer.train_ensemble(X_train, y_train)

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

"""
🔍 基线模型对比模块

【功能说明】
本模块实现多个基线模型的对比评估，包括逻辑回归、随机森林、XGBoost和LightGBM。
通过分层K折交叉验证系统性地评估各模型在金融风险预测任务上的性能，
为后续的模型优化提供基准参考和方向指导。

【对模型训练的影响】
- 性能基准建立：为后续优化提供明确的性能提升目标
- 模型选择指导：识别最适合当前数据集的模型类型
- 超参数调优起点：基于基线模型的表现确定调优重点
- 集成策略制定：了解不同模型的特点，为集成学习提供基础
- 计算资源分配：根据基线模型的训练时间和性能，合理分配后续优化资源

【使用场景和注意事项】
- 必须在特征工程完成后执行，使用处理后的特征数据
- 类别不平衡处理：所有模型都设置了适当的类别权重
- 交叉验证策略：使用分层K折确保每个fold中类别分布一致
- 内存管理：大型数据集可能需要调整n_jobs参数
- 结果保存：评估结果会保存为图表和报告，便于后续分析
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve
import xgboost as xgb
import lightgbm as lgb
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import warnings
warnings.filterwarnings('ignore')


class BaselineModels:
    """
    基线模型类
    """

    def __init__(self, random_state=42):
        self.random_state = random_state
        self.models = {}
        self.results = {}

    def create_models(self, class_weight_ratio):
        """
        🔍 创建基线模型

        【功能说明】
        初始化并配置四个基线模型：逻辑回归、随机森林、XGBoost和LightGBM。
        所有模型都针对金融风控场景的类别不平衡问题进行了专门配置，
        包括设置类别权重、选择合适的评估指标等。

        【参数详解】
        -----------
        class_weight_ratio : float, 必需
            正负样本比例，用于设置类别权重

            为什么使用: 金融风控数据通常存在严重的类别不平衡（违约样本远少于正常样本），
            通过设置类别权重可以平衡模型对两类样本的关注度

            影响分析:
            - 对训练速度: 类别权重会略微增加计算复杂度，但影响很小
            - 对模型准确性: 显著提升对少数类（违约样本）的识别能力
            - 对内存占用: 无显著影响
            - 其他影响: 避免模型偏向多数类，提高业务实用性

        【返回值】
        --------
        无返回值，但会更新self.models字典

            影响: 为后续的交叉验证和模型评估提供配置好的模型实例

        【关键检查点】
        -----------
        1. 逻辑回归配置：设置class_weight和max_iter
        2. 随机森林配置：设置n_estimators、max_depth和class_weight
        3. XGBoost配置：设置scale_pos_weight、eval_metric='auc'
        4. LightGBM配置：设置is_unbalance=True、metric='auc'

        【对模型训练的影响】
        -----------------
        - 基准建立：为后续优化提供明确的性能基准
        - 模型多样性：涵盖线性模型、集成树模型和梯度提升模型
        - 不平衡处理：所有模型都针对类别不平衡进行了优化
        - 超参数合理性：使用经过验证的默认超参数组合
        """
        # 1. 逻辑回归
        lr = LogisticRegression(
            random_state=self.random_state,
            max_iter=1000,
            class_weight={0: 1, 1: class_weight_ratio},
            C=1.0
        )

        # 2. 随机森林
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            random_state=self.random_state,
            class_weight={0: 1, 1: class_weight_ratio},
            n_jobs=-1
        )

        # 3. XGBoost
        xgb_model = xgb.XGBClassifier(
            objective='binary:logistic',
            eval_metric='auc',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=class_weight_ratio,
            random_state=self.random_state,
            use_label_encoder=False,
            verbosity=0
        )

        # 4. LightGBM
        lgb_model = lgb.LGBMClassifier(
            objective='binary',
            metric='auc',
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            is_unbalance=True,
            random_state=self.random_state,
            verbosity=-1
        )

        self.models = {
            'Logistic Regression': lr,
            'Random Forest': rf,
            'XGBoost': xgb_model,
            'LightGBM': lgb_model
        }

        print("=" * 60)
        print("基线模型已创建")
        print("=" * 60)
        for name, model in self.models.items():
            print(f"✓ {name}")

    def cross_validate(self, X, y, n_splits=5):
        """
        分层K折交叉验证

        Parameters:
        -----------
        X : array-like
            特征矩阵
        y : array-like
            标签
        n_splits : int, default=5
            折数
        """
        print("\n" + "=" * 60)
        print(f"开始 {n_splits} 折交叉验证")
        print("=" * 60)

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)

        for name, model in self.models.items():
            print(f"\n[评估模型] {name}")

            cv_scores = []
            fold_scores = []

            for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
                X_train_fold, X_val_fold = X.iloc[train_idx], X.iloc[val_idx]
                y_train_fold, y_val_fold = y.iloc[train_idx], y.iloc[val_idx]

                # 训练
                model.fit(X_train_fold, y_train_fold)

                # 预测
                y_pred_proba = model.predict_proba(X_val_fold)[:, 1]
                auc = roc_auc_score(y_val_fold, y_pred_proba)

                cv_scores.append(auc)
                fold_scores.append((fold + 1, auc))

                print(f"  Fold {fold + 1}: AUC = {auc:.4f}")

            mean_auc = np.mean(cv_scores)
            std_auc = np.std(cv_scores)

            self.results[name] = {
                'mean_auc': mean_auc,
                'std_auc': std_auc,
                'fold_scores': fold_scores,
                'model': model
            }

            print(f"  平均 AUC: {mean_auc:.4f} ± {std_auc:.4f}")

        print("\n" + "=" * 60)
        print("交叉验证完成!")
        print("=" * 60)

    def plot_comparison(self, save_dir='plots'):
        """
        绘制模型对比图

        Parameters:
        -----------
        save_dir : str
            保存目录
        """
        if not self.results:
            print("✗ 没有评估结果")
            return

        os.makedirs(save_dir, exist_ok=True)

        # 准备数据
        model_names = list(self.results.keys())
        mean_aucs = [self.results[name]['mean_auc'] for name in model_names]
        std_aucs = [self.results[name]['std_auc'] for name in model_names]

        # 绘制柱状图
        plt.figure(figsize=(10, 6))
        x_pos = np.arange(len(model_names))
        bars = plt.bar(x_pos, mean_aucs, yerr=std_aucs, capsize=5, alpha=0.7)
        plt.xticks(x_pos, model_names, rotation=45, ha='right')
        plt.ylabel('AUC (Mean ± Std)')
        plt.title('基线模型性能对比 (AUC)')
        plt.ylim(0.6, 1.0)
        plt.grid(axis='y', alpha=0.3)

        # 添加数值标签
        for bar, mean_auc, std_auc in zip(bars, mean_aucs, std_aucs):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                     f'{mean_auc:.4f}\n±{std_auc:.4f}',
                     ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'baseline_comparison.png'), dpi=300, bbox_inches='tight')
        print(f"✓ 模型对比图已保存到 {save_dir}/baseline_comparison.png")
        plt.close()

    def plot_roc_curves(self, X, y, save_dir='plots'):
        """
        绘制所有模型的ROC曲线

        Parameters:
        -----------
        X : array-like
            特征矩阵
        y : array-like
            标签
        save_dir : str
            保存目录
        """
        os.makedirs(save_dir, exist_ok=True)

        plt.figure(figsize=(10, 8))

        for name, result in self.results.items():
            model = result['model']
            y_pred_proba = model.predict_proba(X)[:, 1]
            fpr, tpr, _ = roc_curve(y, y_pred_proba)
            auc = result['mean_auc']

            plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.4f})')

        # 随机猜测线
        plt.plot([0, 1], [0, 1], 'k--', label='Random (AUC=0.5)')

        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('基线模型 ROC 曲线对比')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()

        plt.savefig(os.path.join(save_dir, 'baseline_roc_curves.png'), dpi=300, bbox_inches='tight')
        print(f"✓ ROC曲线图已保存到 {save_dir}/baseline_roc_curves.png")
        plt.close()

    def save_best_model(self, output_dir='models'):
        """
        保存最佳模型

        Parameters:
        -----------
        output_dir : str
            输出目录
        """
        if not self.results:
            print("✗ 没有评估结果")
            return

        # 找到最佳模型
        best_model_name = max(self.results.items(), key=lambda x: x[1]['mean_auc'])[0]
        best_model = self.results[best_model_name]['model']
        best_auc = self.results[best_model_name]['mean_auc']

        os.makedirs(output_dir, exist_ok=True)
        filepath = os.path.join(output_dir, f'best_baseline_model_{best_model_name.replace(" ", "_")}.pkl')

        joblib.dump(best_model, filepath)
        print(f"\n" + "=" * 60)
        print(f"最佳基线模型已保存!")
        print(f"模型: {best_model_name}")
        print(f"AUC: {best_auc:.4f}")
        print(f"路径: {filepath}")
        print("=" * 60)

        return best_model_name, best_model, best_auc

    def generate_report(self, save_dir='plots'):
        """
        生成评估报告

        Parameters:
        -----------
        save_dir : str
            保存目录
        """
        if not self.results:
            print("✗ 没有评估结果")
            return

        report = []
        report.append("=" * 60)
        report.append("基线模型评估报告")
        report.append("=" * 60)
        report.append(f"\n生成时间: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")

        report.append("\n\n1. 模型性能排名")
        report.append("-" * 60)
        sorted_results = sorted(self.results.items(), key=lambda x: x[1]['mean_auc'], reverse=True)

        for rank, (name, result) in enumerate(sorted_results, 1):
            report.append(f"\n{rank}. {name}")
            report.append(f"   平均 AUC: {result['mean_auc']:.4f}")
            report.append(f"   标准差: {result['std_auc']:.4f}")
            report.append(f"   Fold scores: {[f'{auc:.4f}' for _, auc in result['fold_scores']]}")

        # 保存报告
        os.makedirs(save_dir, exist_ok=True)
        report_path = os.path.join(save_dir, 'baseline_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report))

        print(f"\n✓ 评估报告已保存到 {report_path}")


def main():
    """
    主函数
    """
    print("🚀 启动基线模型评估...")

    # 加载处理后的数据
    print("\n[1] 加载处理后的数据...")
    X_train = joblib.load('processed/X_train.pkl')
    y_train = joblib.load('processed/y_train.pkl')

    print(f"✓ 训练特征: {X_train.shape}")
    print(f"✓ 训练标签: {y_train.shape}")

    # 检查NaN值
    nan_cols = X_train.columns[X_train.isnull().any()].tolist()
    if len(nan_cols) > 0:
        print(f"\n⚠️  警告: 数据中存在 {len(nan_cols)} 个特征包含NaN值!")
        print(f"   NaN特征: {nan_cols[:10]}{'...' if len(nan_cols) > 10 else ''}")
        print(f"   NaN总数: {X_train.isnull().sum().sum()}")
        print(f"\n   正在移除包含NaN的样本...")
        # 临时解决方案：删除包含NaN的样本
        mask = ~X_train.isnull().any(axis=1)
        X_train = X_train[mask]
        y_train = y_train[mask]
        print(f"   处理后样本数: {len(X_train)}")
    else:
        print("✓ 检查完成: 数据中没有NaN值")

    # 计算类别不平衡比例
    pos_count = (y_train == 1).sum()
    neg_count = (y_train == 0).sum()
    class_weight_ratio = neg_count / pos_count

    print(f"\n[2] 类别不平衡分析")
    print(f"负样本 (0): {neg_count:,} ({neg_count / len(y_train):.2%})")
    print(f"正样本 (1): {pos_count:,} ({pos_count / len(y_train):.2%})")
    print(f"不平衡比例: {class_weight_ratio:.2f}:1")

    # 创建基线模型
    print("\n[3] 创建基线模型...")
    baseline = BaselineModels(random_state=42)
    baseline.create_models(class_weight_ratio=class_weight_ratio)

    # 交叉验证
    print("\n[4] 交叉验证评估...")
    baseline.cross_validate(X_train, y_train, n_splits=5)

    # 绘制对比图
    print("\n[5] 绘制可视化图表...")
    baseline.plot_comparison()
    baseline.plot_roc_curves(X_train, y_train)

    # 生成报告
    print("\n[6] 生成评估报告...")
    baseline.generate_report()

    # 保存最佳模型
    print("\n[7] 保存最佳模型...")
    best_name, best_model, best_auc = baseline.save_best_model()

    print("\n" + "=" * 60)
    print("✅ 基线模型评估完成!")
    print("=" * 60)


if __name__ == '__main__':
    main()

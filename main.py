"""
主运行脚本
整合所有步骤，提供一键运行和分步运行功能
"""

import argparse
import time
import sys
import os


def run_eda():
    """运行EDA"""
    print("\n" + "=" * 60)
    print("🚀 步骤1: 探索性数据分析")
    print("=" * 60)
    start_time = time.time()

    try:
        from eda import main as eda_main
        eda_main()
        print(f"\n✅ 步骤1完成! 耗时: {time.time() - start_time:.2f}秒")
    except Exception as e:
        print(f"\n❌ 步骤1失败: {e}")
        sys.exit(1)


def run_feature_engineering():
    """运行特征工程"""
    print("\n" + "=" * 60)
    print("🚀 步骤2: 特征工程")
    print("=" * 60)
    start_time = time.time()

    try:
        from feature_engineering import main as fe_main
        fe_main()
        print(f"\n✅ 步骤2完成! 耗时: {time.time() - start_time:.2f}秒")
    except Exception as e:
        print(f"\n❌ 步骤2失败: {e}")
        sys.exit(1)


def run_baseline_models():
    """运行基线模型"""
    print("\n" + "=" * 60)
    print("🚀 步骤3: 基线模型对比")
    print("=" * 60)
    start_time = time.time()

    try:
        from baseline_models import main as baseline_main
        baseline_main()
        print(f"\n✅ 步骤3完成! 耗时: {time.time() - start_time:.2f}秒")
    except Exception as e:
        print(f"\n❌ 步骤3失败: {e}")
        sys.exit(1)


def run_model_optimization():
    """运行模型优化"""
    print("\n" + "=" * 60)
    print("🚀 步骤4: 模型优化")
    print("=" * 60)
    start_time = time.time()

    try:
        from model_optimization import main as opt_main
        opt_main()
        print(f"\n✅ 步骤4完成! 耗时: {time.time() - start_time:.2f}秒")
    except Exception as e:
        print(f"\n❌ 步骤4失败: {e}")
        sys.exit(1)


def run_train_and_predict():
    """运行训练和预测"""
    print("\n" + "=" * 60)
    print("🚀 步骤5: 训练和预测")
    print("=" * 60)
    start_time = time.time()

    try:
        from train_and_predict import train_and_predict
        train_and_predict(use_validation=True, save_submission=True)
        print(f"\n✅ 步骤5完成! 耗时: {time.time() - start_time:.2f}秒")
    except Exception as e:
        print(f"\n❌ 步骤5失败: {e}")
        sys.exit(1)


def run_quick():
    """快速运行（跳过EDA和基线模型）"""
    print("\n" + "=" * 60)
    print("🚀 快速模式: 特征工程 + 模型优化 + 训练预测")
    print("=" * 60)

    total_start_time = time.time()

    # 特征工程
    run_feature_engineering()

    # 模型优化
    run_model_optimization()

    # 训练和预测
    run_train_and_predict()

    print("\n" + "=" * 60)
    print(f"✅ 快速模式完成! 总耗时: {time.time() - total_start_time:.2f}秒")
    print("=" * 60)


def run_all():
    """运行所有步骤"""
    print("\n" + "=" * 60)
    print("🚀 完整流程: EDA → 特征工程 → 基线模型 → 模型优化 → 训练预测")
    print("=" * 60)

    total_start_time = time.time()

    # EDA
    run_eda()

    # 特征工程
    run_feature_engineering()

    # 基线模型
    run_baseline_models()

    # 模型优化
    run_model_optimization()

    # 训练和预测
    run_train_and_predict()

    print("\n" + "=" * 60)
    print(f"✅ 完整流程完成! 总耗时: {time.time() - total_start_time:.2f}秒")
    print("=" * 60)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='天池金融风险预测比赛 - 完整解决方案',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 完整流程（推荐）
  python main.py --all

  # 快速模式（跳过EDA和基线模型）
  python main.py --quick

  # 分步运行
  python main.py --step eda
  python main.py --step feature
  python main.py --step baseline
  python main.py --step optimize
  python main.py --step train

  # 运行特定步骤组合
  python main.py --steps feature optimize train
        """
    )

    parser.add_argument('--all', action='store_true', help='运行完整流程')
    parser.add_argument('--quick', action='store_true', help='快速模式（跳过EDA和基线模型）')
    parser.add_argument('--step', choices=['eda', 'feature', 'baseline', 'optimize', 'train'], help='运行单个步骤')
    parser.add_argument('--steps', nargs='+', choices=['eda', 'feature', 'baseline', 'optimize', 'train'],
                        help='运行多个步骤')

    args = parser.parse_args()

    # 打印欢迎信息
    print("=" * 60)
    print("天池金融风险预测比赛 - 完整解决方案")
    print("=" * 60)
    print(f"当前时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # 检查数据文件
    print("\n[1] 检查数据文件...")
    required_files = ['data/train.csv', 'data/testA.csv']
    for file in required_files:
        if os.path.exists(file):
            print(f"  ✓ {file} 存在")
        else:
            print(f"  ✗ {file} 不存在，请检查!")
            sys.exit(1)

    # 确定运行模式
    if args.all:
        run_all()
    elif args.quick:
        run_quick()
    elif args.step:
        if args.step == 'eda':
            run_eda()
        elif args.step == 'feature':
            run_feature_engineering()
        elif args.step == 'baseline':
            run_baseline_models()
        elif args.step == 'optimize':
            run_model_optimization()
        elif args.step == 'train':
            run_train_and_predict()
    elif args.steps:
        for step in args.steps:
            if step == 'eda':
                run_eda()
            elif step == 'feature':
                run_feature_engineering()
            elif step == 'baseline':
                run_baseline_models()
            elif step == 'optimize':
                run_model_optimization()
            elif step == 'train':
                run_train_and_predict()
    else:
        # 默认运行完整流程
        parser.print_help()
        print("\n" + "=" * 60)
        print("提示: 使用 --all 参数运行完整流程")
        print("=" * 60)


if __name__ == '__main__':
    main()

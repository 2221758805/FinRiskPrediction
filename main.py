"""
🔍 主运行脚本模块

【功能说明】
本模块提供天池金融风险预测项目的完整解决方案入口，整合所有分析和建模步骤。
支持完整流程运行、快速模式运行和分步执行，提供灵活的使用方式和清晰的进度反馈。
通过命令行参数控制执行流程，便于自动化和批量处理。

【对模型训练的影响】
- 流程标准化：确保所有步骤按正确顺序执行，避免遗漏关键步骤
- 错误处理：提供完善的异常处理机制，确保问题及时发现和定位
- 进度监控：实时显示各步骤的执行状态和耗时，便于性能优化
- 灵活性：支持完整流程、快速模式和分步执行，适应不同使用场景
- 可重现性：完整的执行日志和时间记录，确保结果可重现

【使用场景和注意事项】
- 项目启动：使用--all参数运行完整流程（推荐）
- 快速迭代：使用--quick参数跳过EDA和基线模型，直接进行优化和训练
- 调试开发：使用--step参数单独执行特定步骤
- 组合执行：使用--steps参数执行多个指定步骤
- 数据验证：自动检查数据文件是否存在，确保环境准备就绪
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
    """
    🔍 运行完整流程

    【功能说明】
    执行天池金融风险预测项目的完整机器学习流程，包括EDA、特征工程、基线模型、
    模型优化和最终训练预测五个主要步骤。该函数提供端到端的自动化解决方案，
    适合首次运行项目或需要完整分析流程的场景。

    【参数详解】
    -----------
    无参数

        为什么使用: 作为完整的端到端流程，不需要外部参数输入

        影响分析:
        - 对训练速度: 完整流程耗时较长（可能数小时），但提供全面的分析结果
        - 对模型准确性: 通过系统性的分析和优化，获得最佳的模型性能
        - 对计算资源: 需要充足的内存和计算资源，特别是模型优化阶段
        - 其他影响: 生成完整的分析报告、可视化图表和提交文件

    【返回值】
    --------
    无返回值

        影响: 该函数主要产生副作用（执行各步骤、保存文件、打印信息）

    【关键检查点】
    -----------
    1. EDA执行：调用run_eda()进行探索性数据分析
    2. 特征工程：调用run_feature_engineering()进行特征处理
    3. 基线模型：调用run_baseline_models()评估基线性能
    4. 模型优化：调用run_model_optimization()进行超参数优化
    5. 最终训练：调用run_train_and_predict()生成提交文件

    【对模型训练的影响】
    -----------------
    - 流程完整性：确保所有必要步骤都按正确顺序执行
    - 质量保证：系统性的流程减少遗漏关键步骤的风险
    - 文档生成：自动生成完整的分析报告和可视化结果
    - 结果可重现：完整的执行日志和时间记录确保结果可重现
    - 团队协作：标准化的流程便于团队成员理解和协作
    """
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

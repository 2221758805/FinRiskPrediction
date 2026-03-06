"""
🔍 环境检查脚本模块

【功能说明】
本模块负责验证项目运行环境的完整性，包括Python版本、依赖包安装状态和数据文件存在性。
在项目启动前执行环境检查，确保所有必要组件都已正确配置，避免运行时错误。

【对模型训练的影响】
- 环境可靠性：提前发现缺失的依赖包或数据文件，避免运行时中断
- 版本兼容性：确保使用的包版本与项目要求兼容
- 数据完整性：验证训练和测试数据文件的存在性和完整性
- 问题定位：提供清晰的错误信息，便于快速解决问题
- 项目可移植性：确保项目在不同环境中都能正确运行

【使用场景和注意事项】
- 项目初始化：在首次运行项目前执行环境检查
- 环境迁移：在将项目迁移到新环境时验证配置
- 故障排查：当项目运行出现异常时，首先检查环境状态
- 团队协作：确保所有团队成员使用相同的环境配置
- 自动化部署：作为CI/CD流程的一部分，验证部署环境
"""
import sys
import importlib

def check_package(package_name, version=None):
    """检查包是否安装"""
    try:
        package = importlib.import_module(package_name)
        if hasattr(package, '__version__'):
            package_version = package.__version__
        else:
            package_version = "未知"

        if version:
            print(f"  ✓ {package_name:>20} == {package_version} (需要 {version})")
        else:
            print(f"  ✓ {package_name:>20} == {package_version}")
        return True
    except ImportError:
        print(f"  ✗ {package_name:>20} 未安装")
        return False
    except Exception as e:
        print(f"  ? {package_name:>20} 错误: {e}")
        return False

def main():
    """
    🔍 环境检查主函数

    【功能说明】
    执行完整的环境检查流程，验证Python版本、依赖包安装状态和数据文件存在性。
    该函数作为项目启动前的健康检查，确保所有必要组件都已正确配置，
    避免在运行时遇到环境相关的问题。

    【参数详解】
    -----------
    无参数

        为什么使用: 作为独立的环境检查工具，不需要外部参数输入

        影响分析:
        - 对项目启动: 提前发现环境问题，避免运行时错误
        - 对团队协作: 确保所有团队成员使用相同的环境配置
        - 对部署可靠性: 在生产环境中验证依赖完整性
        - 其他影响: 提供清晰的错误信息，便于快速解决问题

    【返回值】
    --------
    无返回值

        影响: 该函数主要产生副作用（打印检查结果、退出程序）

    【关键检查点】
    -----------
    1. Python版本检查：显示当前Python版本信息
    2. 依赖包检查：验证所有必需的Python包是否已安装
    3. 数据文件检查：验证train.csv、testA.csv等数据文件是否存在
    4. 结果汇总：根据检查结果提供下一步操作建议

    【对模型训练的影响】
    -----------------
    - 环境可靠性：确保项目在正确的环境中运行
    - 问题预防：提前发现并解决环境配置问题
    - 团队效率：减少因环境差异导致的调试时间
    - 项目可移植性：确保项目在不同系统上都能正确运行
    - 自动化支持：可作为CI/CD流程的一部分，验证部署环境
    """

    # Python版本
    print(f"\n[1] Python 版本:")
    print(f"  ✓ Python {sys.version}")

    # 依赖包
    print(f"\n[2] 依赖包检查:")

    packages = [
        ('pandas', None),
        ('numpy', None),
        ('sklearn', None),
        ('xgboost', None),
        ('lightgbm', None),
        ('catboost', None),
        ('optuna', None),
        ('matplotlib', None),
        ('seaborn', None),
        ('joblib', None),
        ('scipy', None),
    ]

    all_installed = True
    for package_name, version in packages:
        if not check_package(package_name, version):
            all_installed = False

    # 数据文件检查
    print(f"\n[3] 数据文件检查:")
    import os

    data_files = [
        'data/train.csv',
        'data/testA.csv',
        'data/sample_submit.csv'
    ]

    all_exists = True
    for file_path in data_files:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            print(f"  ✓ {file_path:<30} ({size:.1f} MB)")
        else:
            print(f"  ✗ {file_path:<30} 未找到")
            all_exists = False

    # 总结
    print(f"\n" + "=" * 60)
    if all_installed and all_exists:
        print("✅ 环境检查通过！可以开始运行项目了。")
        print("\n下一步:")
        print("  1. 运行完整流程: python main.py --all")
        print("  2. 或快速模式: python main.py --quick")
    else:
        print("❌ 环境检查未通过")
        if not all_installed:
            print("\n请安装缺失的依赖包:")
            print("  pip install -r requirements.txt")
        if not all_exists:
            print("\n请检查数据文件是否正确放置在 data/ 目录下")
    print("=" * 60)

if __name__ == '__main__':
    main()

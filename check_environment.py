"""
环境检查脚本
验证所有依赖包是否正确安装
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
    print("=" * 60)
    print("环境检查")
    print("=" * 60)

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

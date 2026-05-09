# run_distributed_test.py
import subprocess
import sys
import os

def run_distributed_pytest():
    """使用 torchrun 运行分布式测试并判断结果"""
    
    # 构建命令
    cmd = [
        'torchrun',
        '--nproc_per_node=8',
        '-m', 'pytest',
        'test_schedules_seq1f1b.py',
        '-v',
        '--tb=short'
    ]
    
    # 运行并捕获结果
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    # 检查退出码
    if result.returncode == 0:
        print("✅ 所有分布式测试通过")
        print(f"STDOUT: {result.stdout[-500:]}")  # 最后500字符
        return True
    else:
        print(f"❌ 分布式测试失败，退出码: {result.returncode}")
        print(f"STDERR: {result.stderr[-500:]}")
        return False

if __name__ == "__main__":
    success = run_distributed_pytest()
    sys.exit(0 if success else 1)

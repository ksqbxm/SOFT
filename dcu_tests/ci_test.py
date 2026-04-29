import re
import sys
import json
import argparse
import subprocess
from pathlib import Path

from concurrent.futures import ThreadPoolExecutor, as_completed



def get_args():
    """使用 argparse 解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="file_name - args",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
  python ci_test.py --test_type ut
        """
    )
    
    parser.add_argument(
        "--test_type",
        default="ut",
        choices=["ut", "st", "all"],
        help="输入文件路径"
    )

    parser.add_argument(
        "--dir", 
        nargs="*", 
        help="指定测试目录"
    )

    parser.add_argument(
        "--pattern", 
        default="test_*.sh", 
        help="文件匹配模式"
    )
    

    return parser.parse_args()


class UnitTestRunner:
    def __init__(self):
        self.current_dir = Path(__file__).resolve().parent
    
    def find_unit_tests_dirs(self):
        """fina all unit_tests"""
        candidates = []
        
        # 1. 同级目录
        candidates.append(self.current_dir / "unit_tests")
        
        # 2. 父目录（如果当前文件在子目录中）
        candidates.append(self.current_dir.parent / "unit_tests")
        
        # 3. 当前工作目录
        candidates.append(Path.cwd() / "unit_tests")
        
        # 返回存在的目录
        return [d for d in candidates if d.exists() and d.is_dir()]
    
    def collect_test_files(self, directories=None, pattern="test_*.py"):
        """
        收集测试文件
        
        Args:
            directories: 指定目录列表，None 则自动查找
            pattern: 文件匹配模式
        """
        if directories is None:
            directories = self.find_unit_tests_dirs()
        
        if not directories:
            print("❌ 未找到 unit_tests 目录")
            return []
        
        all_files = []
        for directory in directories:
            files = list(directory.glob(pattern))
            files = [f for f in files if f.is_file()]
            all_files.extend(files)
            print(f"📁 {directory}: 找到 {len(files)} 个文件")
        
        # 去重（按绝对路径）
        seen = set()
        unique_files = []
        for f in sorted(all_files):
            abs_path = f.resolve()
            if abs_path not in seen:
                seen.add(abs_path)
                unique_files.append(f)
        
        return unique_files
    
    def run(self, test_files, coverage=False, parallel=False, markers=None):
        """运行 pytest"""
        if not test_files:
            print("⚠️ 没有测试文件可运行")
            return 0
        
        cmd = [sys.executable, "-m", "pytest", "-v"]
        
        # 覆盖率
        # if coverage:
        #     cmd.extend([
        #         "--cov=megatron/core",
        #         "--cov-report=term-missing",
        #         "--cov-report=html:.coverage_html"
        #     ])
        
        # 并行执行
        # if parallel:
        #     cmd.extend(["-n", "auto"])
        
        # # 标记过滤
        # if markers:
        #     cmd.extend(["-m", markers])
        
        # 添加测试文件
        cmd.extend([str(f) for f in test_files])
        
        print(f"\n🚀 执行: {' '.join(cmd[:10])} ... ({len(test_files)} 个文件)\n")
        
        result = subprocess.run(cmd)
        return result.returncode


class SystemTestRunner:
    def __init__(self):
        self.current_file = Path(__file__).resolve()
        self.current_dir = self.current_file.parent
    
    def find_system_tests_dirs(self):
        """查找所有可能的 system_tests 目录位置"""
        candidates = [
            self.current_dir / "system_tests/",           # 同级目录
            self.current_dir.parent / "system_tests/",   # 父目录
            Path.cwd() / "system_tests/",                # 当前工作目录
        ]
        
        found = [d for d in candidates if d.exists() and d.is_dir()]
        
        print(f"🔍 搜索 system_tests 目录:")
        for d in candidates:
            status = "✅ 找到" if d in found else "❌ 不存在"
            print(f"   {status}: {d}")
        
        return found
    
    def collect_test_files(self, directories=None, pattern="test_*.sh"):
        """
        收集测试脚本文件
        
        Args:
            directories: 指定目录列表，None 则自动查找
            pattern: 文件匹配模式
        """
        if directories is None:
            directories = self.find_system_tests_dirs()
        
        if not directories:
            print("❌ 未找到 system_tests 目录")
            return []
        
        all_files = []
        for directory in directories:
            files = list(directory.glob(pattern))
            files = [f for f in files if f.is_file() and self._is_executable(f)]
            all_files.extend(files)
            print(f"\n📁 {directory}: 找到 {len(files)} 个可执行脚本")
        
        # 去重（按绝对路径）
        seen = set()
        unique_files = []
        for f in sorted(all_files):
            abs_path = f.resolve()
            if abs_path not in seen:
                seen.add(abs_path)
                unique_files.append(f)
        
        return unique_files
    
    def _is_executable(self, file_path):
        """检查文件是否可执行（有执行权限或是 .sh 脚本）"""
        return file_path.suffix == ".sh" and file_path.stat().st_mode & 0o444

    def check_performance_result(self, case_name, skip_first=2):
        st_path = self.current_dir / "system_tests"
        result_log_dir = st_path / "result_log"
        log_file = result_log_dir / f"{case_name}.log"
        json_file = st_path / "base_line.json"

        if not log_file.exists():
            print(f"[ERROR] Log file not found: {log_file}")
            return False

        if not json_file.exists():
            print(f"[ERROR] JSON file not found: {json_file}")
            return False

        # 解析所有 TFLOP/s/GPU 数值
        tflops_values = []

        try:
            with open(log_file, "r", encoding='utf-8') as f:
                for line in f:
                    if 'throughput per GPU (TFLOP/s/GPU)' in line:
                        # 提取数字
                        match = re.search(r'TFLOP/s/GPU\):\s*([\d.eE+-]+)', line)
                        if match:
                            tflops_values.append(float(match.group(1)))

            if not tflops_values:
                print(f"[ERROR] No 'throughput per GPU (TFLOP/s/GPU)' found in log file")
                return False

            print(f"[INFO] Found {len(tflops_values)} TFLOP/s/GPU values: {tflops_values}")

            # 3. 检查数值数量是否足够
            if len(tflops_values) <= skip_first:
                print(
                    f"[ERROR] Need at least {skip_first + 1} values to calculate average after removing first {skip_first}, but got {len(tflops_values)}")
                return False

            # 4. 去掉前 skip_first 个，取平均值
            remaining_values = tflops_values[skip_first:]
            avg_tflops = sum(remaining_values) / len(remaining_values)

            print(f"[OK] Removed first {skip_first} values: {tflops_values[:skip_first]}")
            print(f"[OK] Remaining {len(remaining_values)} values: {remaining_values}")
            print(f"[OK] Average TFLOP/s/GPU: {avg_tflops:.2f}")

        except Exception as e:
            print(f"[ERROR] Failed to read/parse log file: {e}")
            return False

        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except json.JSONDecodeError as e:
            print(f"[ERROR] Invalid JSON format in {json_file}: {e}")
            return False
        except Exception as e:
            print(f"[ERROR] Failed to read {json_file}: {e}")
            return False

        if "performance" not in data:
            print(f"[ERROR] performance key not found in {json_file}")
            print(f"[INFO] Available top-level keys: {list(data.keys())}")
            return False

        performance_data = data["performance"]

        if case_name not in performance_data:
            print(f"[ERROR] Case '{case_name}' not found in performance data")
            if performance_data:
                print(f"[INFO] Available keys: {list(performance_data.keys())}")
            else:
                print(f"[INFO] performance data is empty")
            return False

        value = performance_data[case_name]

        return True if avg_tflops > float(value) else False


    def run_single_test(self, test_file, timeout=300):
        """
        运行单个测试脚本
        
        Args:
            test_file: 测试文件路径
            timeout: 超时时间（秒）
        
        Returns:
            (test_file, success, stdout, stderr, return_code)
        """
        test_file = Path(test_file)
        
        print(f"\n{'='*60}")
        print(f"🧪 运行: {test_file.name}")
        print(f"📍 路径: {test_file}")
        print(f"{'='*60}")

        try:
            # 使用 bash 运行脚本
            result = subprocess.run(
                ["bash", f"/share_zhipu/home/zptest/fugx1/code/dcu_megatron/dcu_megatron/tests/system_tests/run_st_test.sh", str(test_file.stem)],
                cwd=test_file.parent, #self.current_dir,  # 在脚本所在目录运行
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._prepare_env()
            )
            success = result.returncode == 0
            
            if success:
                if self.check_performance_result(test_file.stem):
                    print(f"✅ 通过 (exit code: {result.returncode})")
                else:
                    print(f"❌ 失败 (exit code: {result.returncode})")
                    success = False
            else:
                print(f"❌ 失败 (exit code: {result.returncode})")
            
            # 打印输出
            # if result.stdout:
            #     print(f"\n📤 STDOUT:\n{result.stdout[:2000]}")  # 限制长度
            # if result.stderr:
            #     print(f"\n📥 STDERR:\n{result.stderr[:2000]}")
            
            return (test_file, success, result.stdout, result.stderr, result.returncode)
        except subprocess.TimeoutExpired:
            print(f"⏱️ 超时 (> {timeout}s)")
            return (test_file, False, "", f"Timeout after {timeout}s", -1)
        except Exception as e:
            print(f"💥 异常: {e}")
            return (test_file, False, "", str(e), -1)
    
    def _prepare_env(self):
        """准备环境变量"""
        import os
        env = os.environ.copy()
        # 可以添加自定义环境变量
        env["SYSTEM_TEST"] = "1"
        return env
    
    def run_all(self, test_files, parallel=False, max_workers=4, stop_on_fail=False):
        """
        运行所有测试
        
        Args:
            test_files: 测试文件列表
            parallel: 是否并行执行
            max_workers: 并行工作数
            stop_on_fail: 遇到失败是否停止
        """
        if not test_files:
            print("⚠️ 没有测试文件可运行")
            return 0
        
        total = len(test_files)
        passed = 0
        failed = 0
        
        print(f"\n{'#'*60}")
        print(f"# 开始运行 {total} 个系统测试")
        print(f"# 模式: {'并行' if parallel else '串行'}")
        print(f"{'#'*60}")
        
        if parallel:
            # 并行执行
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(self.run_single_test, f): f 
                    for f in test_files
                }
                
                for future in as_completed(futures):
                    test_file, success, stdout, stderr, rc = future.result()
                    
                    if success:
                        passed += 1
                    else:
                        failed += 1
                        if stop_on_fail:
                            print(f"\n🛑 遇到失败，停止运行")
                            executor.shutdown(wait=False)
                            break
        else:
            # 串行执行
            for test_file in test_files:
                _, success, _, _, _ = self.run_single_test(test_file)
                
                if success:
                    passed += 1
                else:
                    failed += 1
                    if stop_on_fail:
                        print(f"\n🛑 遇到失败，停止运行")
                        break
        
        # 汇总报告
        print(f"\n{'#'*60}")
        print(f"# 测试完成")
        print(f"# 总计: {total} | 通过: {passed} ✅ | 失败: {failed} ❌")
        print(f"{'#'*60}")
        
        return 0 if failed == 0 else 1



def main():
    args = get_args()
    if args.test_type == "ut":
        runner = UnitTestRunner()
        directories = [Path(d) for d in args.dir] if args.dir else None
        test_files = runner.collect_test_files(directories, args.pattern)
        runner.run(test_files)
    elif args.test_type == "st":
        runner = SystemTestRunner()
        directories = [Path(d) for d in args.dir] if args.dir else None
        test_files = runner.collect_test_files(directories, args.pattern)
        print("test_files:", test_files)
        exit_code = runner.run_all(
        test_files=test_files,
        stop_on_fail=False
    )
    elif args.test_type == "all":
        pass


if __name__ == "__main__":
    main()
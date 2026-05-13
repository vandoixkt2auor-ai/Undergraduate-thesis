"""
优化版批处理运行脚本
- 改进任务调度
- 添加更好的进度显示
- 改进错误处理
- 添加类型注解

CLI:
  python 2_run_batch_optimized.py                              # 默认 sim_pcb_train_data
  python 2_run_batch_optimized.py --dir sim_pcb_air30_data     # 指定场景目录
  python 2_run_batch_optimized.py --dir sim_pcb_banzi_data --gpus 0,1 --workers 2
"""
import argparse
import os
import sys
import glob
import time
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List, Tuple, Optional
from tqdm import tqdm


@dataclass
class BatchConfig:
    """批处理配置"""
    input_dir: str = os.path.join(os.path.dirname(__file__), "sim_pcb_air30_data")
    traces: int = 256
    use_cuda: bool = True  # 是否使用GPU
    gpu_list: List[int] = None
    max_workers: int = 3
    run_only_a: bool = False
    test_limit: int = 0  # 0表示运行全部，>0表示只运行前N个

    def __post_init__(self):
        if self.gpu_list is None:
            self.gpu_list = [0]


def find_merge_script() -> Optional[str]:
    """查找 outputfiles_merge.py"""
    roots = [os.getcwd(), os.path.abspath(os.path.join(os.getcwd(), "..")), os.path.dirname(sys.executable)]
    seen = set()

    for root in roots:
        if root in seen or not os.path.exists(root):
            continue
        seen.add(root)
        for dirpath, _, filenames in os.walk(root):
            if "outputfiles_merge.py" in filenames:
                return os.path.join(dirpath, "outputfiles_merge.py")
    return None


def run_simulation(in_file: str, gpu_id: int, traces: int, merge_script: str, use_cuda: bool = True) -> Tuple[bool, str, float]:
    """
    运行单个仿真任务

    Returns:
        (success, message, elapsed_time)
    """
    file_name = os.path.basename(in_file)
    base_name_path = os.path.splitext(in_file)[0]
    target_file = f"{base_name_path}.out"
    merged_file = f"{base_name_path}_merged.out"

    if os.path.exists(target_file):
        return True, f"⏩ {file_name} 已存在", 0.0

    start_t = time.time()

    try:
        # 使用 PyCharm 的 Python 解释器（纯英文路径，支持GPU）
        python_exe = r"E:\py\python.exe"
        cmd_sim = [python_exe, "-m", "gprMax", in_file, "-n", str(traces)]

        # 根据配置决定是否使用GPU
        if use_cuda:
            cmd_sim.extend(["-gpu", str(gpu_id)])

        result = subprocess.run(cmd_sim, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        # 合并输出
        cmd_merge = [sys.executable, merge_script, base_name_path, "--remove-files"]
        subprocess.run(cmd_merge, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        # 强制清理所有编号碎片文件（防止merge的--remove-files遗漏）
        for f in glob.glob(f"{base_name_path}[0-9]*.out"):
            try:
                os.remove(f)
            except OSError:
                pass

        # 重命名
        if os.path.exists(merged_file):
            if os.path.exists(target_file):
                os.remove(target_file)
            os.rename(merged_file, target_file)
            elapsed = time.time() - start_t
            return True, f"✅ {file_name} ({elapsed:.1f}s)", elapsed
        else:
            return False, f"⚠️  {file_name} 未找到合并文件", 0.0

    except subprocess.CalledProcessError as e:
        error_msg = e.stderr if e.stderr else "未知错误"
        return False, f"❌ {file_name} 仿真失败: {error_msg[:500]}", 0.0
    except Exception as e:
        return False, f"❌ {file_name} 错误: {e}", 0.0


def main():
    parser = argparse.ArgumentParser(description="gprMax 批处理仿真运行器")
    parser.add_argument("--dir", type=str, default=None,
                        help="仿真输入目录，默认 sim_pcb_train_data")
    parser.add_argument("--gpus", type=str, default="0",
                        help="GPU id 列表（逗号分隔），如 '0' 或 '0,1'")
    parser.add_argument("--workers", type=int, default=1,
                        help="并行任务数，建议与 GPU 数相同")
    parser.add_argument("--test_limit", type=int, default=0,
                        help="仅跑前 N 个（0=全部）")
    parser.add_argument("--cpu", action="store_true",
                        help="使用 CPU（默认 GPU）")
    args = parser.parse_args()

    gpu_list = [int(x) for x in args.gpus.split(",") if x.strip()]

    cfg = BatchConfig(
        gpu_list=gpu_list,
        max_workers=args.workers,
        test_limit=args.test_limit,
        use_cuda=not args.cpu,
    )
    if args.dir:
        cfg.input_dir = args.dir if os.path.isabs(args.dir) else os.path.join(os.path.dirname(__file__), args.dir)

    # 检查环境
    merge_script = find_merge_script()
    if not merge_script:
        print("❌ 找不到 outputfiles_merge.py")
        return

    if not os.path.exists(cfg.input_dir):
        print(f"❌ 找不到输入目录 {cfg.input_dir}")
        return

    # 扫描任务
    pattern = os.path.join(cfg.input_dir, "*_A.in" if cfg.run_only_a else "*.in")
    all_files = sorted(glob.glob(pattern))
    todo_files = [f for f in all_files if not os.path.exists(f.replace(".in", ".out"))]

    # 如果设置了测试限制，只运行前N个
    if cfg.test_limit > 0:
        todo_files = todo_files[:cfg.test_limit]

    if not todo_files:
        print("🎉 所有任务已完成！")
        return

    print(f"🚀 并行批处理 ({'GPU' if cfg.use_cuda else 'CPU'}: {cfg.gpu_list if cfg.use_cuda else 'N/A'}, 并行数: {cfg.max_workers})")
    print(f"📂 待处理: {len(todo_files)}/{len(all_files)}")

    # 分配任务
    tasks = [(f, cfg.gpu_list[i % len(cfg.gpu_list)], cfg.traces, merge_script, cfg.use_cuda)
             for i, f in enumerate(todo_files)]

    start_time = time.time()
    success_count = 0
    total_sim_time = 0.0

    # 并行执行（使用进程池）
    with ProcessPoolExecutor(max_workers=cfg.max_workers) as executor:
        futures = {executor.submit(run_simulation, *task): task[0] for task in tasks}

        # 优化的进度条：显示速度、剩余时间、百分比
        with tqdm(
            total=len(tasks),
            desc="🚀 仿真进度",
            unit="个",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
            dynamic_ncols=True,
            file=sys.stdout,
            mininterval=0.1
        ) as pbar:
            for future in as_completed(futures):
                success, msg, elapsed = future.result()
                if success:
                    success_count += 1
                    total_sim_time += elapsed

                # 格式化输出消息
                tqdm.write(f"  {msg}")

                # 更新进度条后缀信息
                pbar.set_postfix({
                    "成功": success_count,
                    "失败": pbar.n + 1 - success_count
                })
                pbar.update(1)

    total_time = time.time() - start_time
    print(f"\n✅ 完成: {success_count}/{len(todo_files)} 成功")
    print(f"⏱️  总耗时: {total_time/60:.2f} 分钟, 平均: {total_time/len(todo_files):.1f}s/个")


if __name__ == "__main__":
    main()


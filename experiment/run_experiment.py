# run_experiment.py
"""PlanE 异步 DFL 模拟实验入口脚本.

用法:
    cd PlanE/experiment
    conda run --no-capture-output -n Py310 python run_experiment.py --config config/config_smoke_test.yaml
"""

import os
import sys
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config_loader import load_config, resolve_method
from src.carry import AsyncDFLSimulator
from src.utils import MakeOutDir


def main():
    parser = argparse.ArgumentParser(description="PlanE: 异步 DFL 模拟实验")
    parser.add_argument("--config", type=str, default="config/config_default.yaml",
                        help="实验组配置路径")
    args = parser.parse_args()

    # experiment 目录 (本脚本所在目录)
    experiment_dir = os.path.dirname(os.path.abspath(__file__))

    # 加载配置 (默认 + 实验组)
    # 相对路径相对 experiment 目录解析 (兼容从任意 cwd 运行)
    default_path = os.path.join(experiment_dir, "config", "config_default.yaml")
    override_path = args.config
    if override_path and not os.path.isabs(override_path):
        override_path = os.path.join(experiment_dir, override_path)
    config = load_config(default_path, override_path)

    # 方法层选择 (none/pan/subset): 互斥校验 + PAN 自动导入与模型绑定
    # 必须在创建结果目录之前完成, 使目录名体现实际使用的模型 (如 ..._AlexCifarNetPAN_)
    method_name = resolve_method(config)

    # 创建结果目录
    res_root = config["system"].get("res_root", "results")
    if not os.path.isabs(res_root):
        res_root = os.path.join(experiment_dir, res_root)
    dataset = config["system"]["dataset"]
    model = config["system"]["model"]
    algorithm = str(config.get("algorithm", "dfedavg")).lower()
    # 目录名包含: 数据集_模型_聚合算法_方法层_时间戳
    # 例: CIFAR10_AlexCifarNetPAN_dfedavg_pan_20260924_114220
    result_dir = MakeOutDir(res_root, dataset, model,
                            algorithm=algorithm, method=method_name)

    # 保存配置副本
    with open(os.path.join(result_dir, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, default_flow_style=False)
    print(f"[run] 配置副本已保存: {os.path.join(result_dir, 'config.yaml')}")

    # 运行仿真
    print(f"\n{'='*60}")
    print(f"实验: {config['system']['model']} on {config['system']['dataset']}")
    print(f"客户端数: {config['system']['num_client']}")
    print(f"拓扑: {config['system'].get('topology_type', 'random')}")
    print(f"轮数: {config['system']['num_round']}")
    print(f"聚合算法: {algorithm}")
    print(f"方法层: {method_name} (pan=位置感知神经元 / subset=子集构造 / none=不处理置换错位)")
    print(f"测试模式: {config.get('experiment', {}).get('test_mode', False)}")
    print(f"结果目录: {result_dir}")
    print(f"{'='*60}\n")

    sim = AsyncDFLSimulator(config, result_dir)
    summary = sim.run()

    print(f"\n{'='*60}")
    print("实验完成!")
    print(f"  总事件数: {summary.get('total_events', 0)}")
    print(f"  通信统计: {summary.get('comm_stats', {})}")
    print(f"  采集次数: {summary.get('collect_count', 0)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

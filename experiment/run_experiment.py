# run_experiment.py
"""PlanE 异步 DFL 模拟实验入口脚本.

用法:
    cd PlanE/experiment
    conda run --no-capture-output -n Py310 python run_experiment.py --config config/config_smoke_test.yaml

命令行覆盖参数 (可选, 优先级高于配置文件; 未提供的参数仍从配置文件加载):
    --num-client N                  客户端数量 (system.num_client)
    --dataset NAME                  数据集 (system.dataset)
    --model NAME                    模型 (system.model)
    --i-seed N                      全局随机种子 (system.i_seed)
    --non-iid-alpha F               Dirichlet Non-IID 浓度 (system.non_iid_alpha)
    --record-train-finish-interval N 每 N 次 TRAIN_FINISH 采集一次指标
    --method-name {none,pan,subset,dimat,tna,svd} 方法层 (method.name)
    --algorithm NAME                聚合算法 (algorithm)
    --lr F                          学习率 (client.lr)
    --batch-size N                  本地 batch 大小 (client.batch_size)
    --num-local-epoch N             本地 epoch 数 (client.num_local_epoch)
    --num-round N                   每客户端最少通信轮数 (system.num_round)
    --checkpoint-interval N         断点周期保存间隔 (秒, 覆盖 checkpoint.interval_seconds)

断点恢复参数:
    --result-dir PATH               显式指定输出目录 (跳过带时间戳的自动命名);
                                    恢复任务通过该参数直接定位断点
    --resume                        从 <result-dir>/checkpoint/ 恢复断点续跑
                                    (须同时指定 --result-dir; 优先加载该目录内
                                    config.yaml 保证配置一致)

示例:
    python run_experiment.py --config config/config_default.yaml \
        --num-client 20 --dataset CIFAR100 --model AlexCifarNet \
        --i-seed 777 --non-iid-alpha 0.3 --record-train-finish-interval 5 \
        --method-name pan --algorithm dfedavg

    # 指定输出目录运行 (周期性保存断点到该目录 checkpoint/ 子目录)
    python run_experiment.py --config config/config_default.yaml --result-dir results/my_run

    # 异常中断后恢复续跑
    python run_experiment.py --result-dir results/my_run --resume
"""

import os
import sys
import argparse
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config_loader import load_config, resolve_method, VALID_METHOD_NAMES
from src.carry import AsyncDFLSimulator
from src.utils import MakeOutDir


def _method_name_arg(value: str) -> str:
    """argparse 类型校验: method-name 仅接受 none/pan/subset/dimat/tna/svd
    (大小写不敏感)."""
    name = str(value).strip().lower()
    if name not in VALID_METHOD_NAMES:
        raise argparse.ArgumentTypeError(
            f"method-name 必须是 {VALID_METHOD_NAMES} 之一, 实际: {value!r}\n"
            f"  - none  : 不使用增强方法\n"
            f"  - pan   : PAN 位置感知神经元\n"
            f"  - subset: 子集构造\n"
            f"  - dimat : DIMAT 去中心化迭代合并-训练 (宿主算法仅 dfedavg/dsgd)\n"
            f"  - tna   : 固定神经元锚点 (TNA-PFN, 已实现)\n"
            f"  - svd   : 30% 截断 SVD 低秩分解 (训练后分解/传输因子, 聚合端还原)"
        )
    return name


def build_parser() -> argparse.ArgumentParser:
    """构建命令行参数解析器 (配置文件路径 + 可选覆盖参数)."""
    parser = argparse.ArgumentParser(description="PlanE: 异步 DFL 模拟实验")
    parser.add_argument("--config", type=str, default="config/config_default.yaml",
                        help="实验组配置路径")
    # --- 命令行覆盖参数 (优先级最高, 均为可选) ---
    # 同时接受连字符与下划线两种写法 (如 --num-client / --num_client)
    parser.add_argument("--num-client", "--num_client", dest="num_client",
                        type=int, default=None,
                        help="客户端数量 (覆盖 system.num_client)")
    parser.add_argument("--dataset", type=str, default=None,
                        help="数据集名称 (覆盖 system.dataset)")
    parser.add_argument("--model", type=str, default=None,
                        help="模型名称 (覆盖 system.model)")
    parser.add_argument("--i-seed", "--i_seed", dest="i_seed",
                        type=int, default=None,
                        help="全局随机种子 (覆盖 system.i_seed)")
    parser.add_argument("--non-iid-alpha", "--non_iid_alpha", dest="non_iid_alpha",
                        type=float, default=None,
                        help="Dirichlet Non-IID 浓度参数 (覆盖 system.non_iid_alpha)")
    parser.add_argument("--record-train-finish-interval",
                        "--record_train_finish_interval",
                        dest="record_train_finish_interval",
                        type=int, default=None,
                        help="每 N 次 TRAIN_FINISH 触发一次指标采集 "
                             "(覆盖 system.record_train_finish_interval)")
    parser.add_argument("--method-name", "--method_name", dest="method_name",
                        type=_method_name_arg, default=None,
                        help="方法层: none/pan/subset/dimat/tna/svd (覆盖 method.name; "
                             "dimat 宿主算法仅 dfedavg/dsgd; "
                             "tna 与 svd 均已实现)")
    parser.add_argument("--algorithm", type=str, default=None,
                        help="聚合算法: dfedavg/dfedsam/dspodfl/dsgd (覆盖 algorithm)")
    # --- 训练超参数覆盖 (client 段与 system.num_round) ---
    parser.add_argument("--lr", type=float, default=None,
                        help="学习率 (覆盖 client.lr)")
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size",
                        type=int, default=None,
                        help="本地训练 batch 大小 (覆盖 client.batch_size)")
    parser.add_argument("--num-local-epoch", "--num_local_epoch",
                        dest="num_local_epoch", type=int, default=None,
                        help="本地训练 epoch 数 (覆盖 client.num_local_epoch)")
    parser.add_argument("--num-round", "--num_round", dest="num_round",
                        type=int, default=None,
                        help="每客户端最少通信轮数 (覆盖 system.num_round)")
    # --- 断点恢复 ---
    parser.add_argument("--checkpoint-interval", "--checkpoint_interval",
                        dest="checkpoint_interval",
                        type=float, default=None,
                        help="断点周期保存间隔 (秒, 覆盖 checkpoint.interval_seconds)")
    parser.add_argument("--checkpoint-keep-generations",
                        "--checkpoint_keep_generations",
                        dest="checkpoint_keep_generations",
                        type=int, default=None,
                        help="断点保留最近几代 (默认 2; 超出窗口的最旧代整体回收)")
    parser.add_argument("--checkpoint-async", "--checkpoint_async",
                        dest="checkpoint_async", action="store_true",
                        help="断点异步写 (后台线程序列化, 降低主循环阻塞)")
    # --- 断点恢复参数 ---
    parser.add_argument("--result-dir", "--result_dir", dest="result_dir",
                        type=str, default=None,
                        help="显式指定输出目录 (跳过时间戳自动命名); "
                             "恢复任务通过该参数直接定位断点")
    parser.add_argument("--resume", action="store_true",
                        help="从 --result-dir 指定的输出目录 checkpoint/ 子目录 "
                             "恢复断点续跑 (须同时指定 --result-dir)")
    return parser


def apply_cli_overrides(config: dict, args: argparse.Namespace) -> list:
    """将命令行参数覆盖到配置 dict (就地修改).

    优先级: 命令行 > 实验组配置 > 默认配置.
    仅覆盖命令行显式提供的参数 (None 表示未提供, 保持配置文件原值).

    Args:
        config: 合并后的配置 dict (会被就地修改)
        args: 解析后的命令行参数

    Returns:
        被覆盖的参数名列表 (用于日志输出)
    """
    overridden = []
    system = config.setdefault("system", {})
    client = config.setdefault("client", {})

    def _set_system(key, value):
        if value is not None:
            system[key] = value
            overridden.append(f"system.{key}")

    def _set_client(key, value):
        if value is not None:
            client[key] = value
            overridden.append(f"client.{key}")

    _set_system("num_client", args.num_client)
    _set_system("dataset", args.dataset)
    _set_system("model", args.model)
    _set_system("i_seed", args.i_seed)
    _set_system("non_iid_alpha", args.non_iid_alpha)
    _set_system("record_train_finish_interval", args.record_train_finish_interval)
    _set_system("num_round", args.num_round)
    _set_client("lr", args.lr)
    _set_client("batch_size", args.batch_size)
    _set_client("num_local_epoch", args.num_local_epoch)

    if args.method_name is not None:
        method_node = config.get("method")
        if not isinstance(method_node, dict):  # 兼容 method: "pan" 简写
            method_node = {}
        method_node["name"] = args.method_name
        config["method"] = method_node
        overridden.append("method.name")

    if args.algorithm is not None:
        config["algorithm"] = str(args.algorithm).strip().lower()
        overridden.append("algorithm")

    return overridden


def main():
    parser = build_parser()
    args = parser.parse_args()

    # experiment 目录 (本脚本所在目录)
    experiment_dir = os.path.dirname(os.path.abspath(__file__))

    # 加载配置 (默认 + 实验组)
    # 相对路径相对 experiment 目录解析 (兼容从任意 cwd 运行)
    default_path = os.path.join(experiment_dir, "config", "config_default.yaml")
    override_path = args.config
    if override_path and not os.path.isabs(override_path):
        override_path = os.path.join(experiment_dir, override_path)

    # --- 结果目录与断点恢复 ---
    # 恢复模式: 必须指定 --result-dir, 优先加载该目录内的 config.yaml
    # (运行时的完整配置副本), 保证恢复配置与断点一致
    if args.resume:
        if not args.result_dir:
            parser.error("--resume 需要同时指定 --result-dir <输出目录>")
        result_dir = os.path.abspath(args.result_dir)
        if not os.path.isdir(result_dir):
            parser.error(f"--result-dir 不存在: {result_dir}")
        saved_cfg_path = os.path.join(result_dir, "config.yaml")
        if os.path.exists(saved_cfg_path):
            with open(saved_cfg_path, "r", encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
            print(f"[run] 恢复模式: 已加载输出目录配置副本 {saved_cfg_path}")
        else:
            config = load_config(default_path, override_path)
            print(f"[run] 警告: 输出目录内无 config.yaml, 回退到 --config 加载")
    elif args.result_dir:
        # 显式输出目录 (跳过带时间戳的自动命名, 便于已知路径恢复)
        result_dir = os.path.abspath(args.result_dir)
        os.makedirs(result_dir, exist_ok=True)
        config = load_config(default_path, override_path)
    else:
        config = load_config(default_path, override_path)

    # 命令行参数覆盖 (优先级最高), 须在方法层解析与目录命名之前完成,
    # 使结果目录名体现命令行最新配置 (如 --model/--method-name/--algorithm)
    overridden = apply_cli_overrides(config, args)
    if args.checkpoint_interval is not None:
        config.setdefault("checkpoint", {})["interval_seconds"] = args.checkpoint_interval
        overridden.append("checkpoint.interval_seconds")
    if args.checkpoint_keep_generations is not None:
        config.setdefault("checkpoint", {})["keep_generations"] = \
            args.checkpoint_keep_generations
        overridden.append("checkpoint.keep_generations")
    if args.checkpoint_async:
        config.setdefault("checkpoint", {})["async_write"] = True
        overridden.append("checkpoint.async_write")
    if overridden:
        print(f"[run] 命令行覆盖参数: {', '.join(overridden)}")

    # 方法层选择 (none/pan/subset/dimat/tna): 互斥校验 + PAN 自动导入与模型绑定
    # 必须在创建结果目录之前完成, 使目录名体现实际使用的模型 (如 ..._AlexCifarNetPAN_)
    method_name = resolve_method(config)

    # 聚合算法 (摘要输出用; 恢复/显式目录模式下同样需要)
    algorithm = str(config.get("algorithm", "dfedavg")).lower()

    # 创建结果目录 (恢复/显式目录模式已在上面确定, 此处仅处理自动命名)
    if not args.resume and not args.result_dir:
        res_root = config["system"].get("res_root", "results")
        if not os.path.isabs(res_root):
            res_root = os.path.join(experiment_dir, res_root)
        dataset = config["system"]["dataset"]
        model = config["system"]["model"]
        # 目录名包含: 数据集_模型_聚合算法_方法层_时间戳
        # 例: CIFAR10_AlexCifarNetPAN_dfedavg_pan_20260924_114220
        result_dir = MakeOutDir(res_root, dataset, model,
                                algorithm=algorithm, method=method_name)

    # SVD 方法: 任务开始前对当前模型+数据做一次同机实测标定 (A/B 与 B/A).
    # 标定结果写入 result_dir/SVD_Calibration/, 并注入 config 供仿真时间换算。
    if method_name == "svd":
        from src.svd import calibrate_svd

        svd_params = (config.get("svd") or {}).get("params") or {}
        existing_calibration = svd_params.get("calibration")
        if args.resume and existing_calibration:
            print("[run] 断点恢复: 复用 config.yaml 中已有的 SVD 标定结果")
        else:
            calibration = calibrate_svd(config, result_dir)
            config.setdefault("svd", {}).setdefault("params", {})["calibration"] = calibration
            print(
                f"[run] SVD 任务前实测标定完成 | "
                f"A={calibration['train_batch128_median_ms']:.4f}ms | "
                f"B={calibration['svd_lowrank_median_ms']:.4f}ms | "
                f"B/A={calibration['svd_to_train_batch128_ratio']:.4f} | "
                f"文档={os.path.join(result_dir, 'SVD_Calibration')}"
            )
            if calibration.get("fallback_note"):
                print(f"[run] 注意: {calibration['fallback_note']}")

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
    print(f"方法层: {method_name} (pan=位置感知神经元 / subset=子集构造 / "
          f"dimat=去中心化迭代合并-训练 / tna=固定神经元锚点 / "
          f"svd=30%截断低秩分解 / none=不处理置换错位)")
    print(f"测试模式: {config.get('experiment', {}).get('test_mode', False)}")
    print(f"结果目录: {result_dir}")
    print(f"{'='*60}\n")

    sim = AsyncDFLSimulator(config, result_dir, resume=args.resume)
    try:
        summary = sim.run()
    except KeyboardInterrupt:
        # 仿真器已在中断时保存断点并保留文件 (异常中断不清理)
        print(f"\n[run] 训练被中断, 断点已保留于: {os.path.join(result_dir, 'checkpoint')}")
        print(f"[run] 恢复命令: python run_experiment.py --result-dir {result_dir} --resume")
        sys.exit(130)

    print(f"\n{'='*60}")
    print("实验完成!")
    print(f"  总事件数: {summary.get('total_events', 0)}")
    print(f"  通信统计: {summary.get('comm_stats', {})}")
    print(f"  采集次数: {summary.get('collect_count', 0)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

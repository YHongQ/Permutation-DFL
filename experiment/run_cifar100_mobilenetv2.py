# run_cifar100_mobilenetv2.py
"""CIFAR-100 + MobileNetV2 训练与评估启动脚本.

等价于:
    python run_experiment.py --config config/config_cifar100_mobilenetv2.yaml
额外命令行参数会原样透传 (覆盖配置文件, 优先级最高), 例如:
    python run_cifar100_mobilenetv2.py --num-round 500 --lr 0.05 --method-name subset

输出 (与项目其他实验完全一致):
  - results/CIFAR100_MobileNetV2_<algorithm>_<method>_<timestamp>/
      CarryLog/client_metrics.xlsx   (Loss/Accuracy 逐次采集, 含 T=0 初始准确率)
      CarryLog/results_summary.yaml  (实验摘要)
      figures/avg_accuracy.png 等     (准确率/损失曲线)
  训练过程损失/准确率逐次输出至 logs/RecordLog.log;
  最终测试准确率见日志 "历史平均最大准确率=... @ T=...s" 与 results_summary.yaml.
"""

import sys

# --- 透传额外命令行参数 (追加在默认 config 之后) ---
_extra = sys.argv[1:]
sys.argv = ["run_experiment.py",
            "--config", "config/config_cifar100_mobilenetv2.yaml"] + _extra

from run_experiment import main

if __name__ == "__main__":
    main()

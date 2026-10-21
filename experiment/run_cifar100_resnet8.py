# run_cifar100_resnet8.py
"""CIFAR-100 + ResNet8 训练与评估启动脚本.

等价于:
    python run_experiment.py --config config/config_cifar100_resnet8.yaml
额外命令行参数会原样透传 (覆盖配置文件, 优先级最高), 例如:
    python run_cifar100_resnet8.py --num-round 500 --lr 0.05 --method-name subset

输出:
  - results/CIFAR100_ResNet8_<algorithm>_<method>_<timestamp>/
      CarryLog/client_metrics.xlsx   (Loss/Accuracy 逐次采集, 含 T=0 初始准确率)
      CarryLog/results_summary.yaml  (实验摘要: 通信统计/历史最佳准确率等)
      figures/avg_accuracy.png 等     (准确率/损失曲线)
  训练过程中 RecordLog.log 逐次输出 mean_loss / mean_acc;
  最终测试准确率见日志 "历史平均最大准确率=... @ T=...s" 与 results_summary.yaml.
"""

import os
import sys

# --- 透传额外命令行参数 (追加在默认 config 之后) ---
_extra = sys.argv[1:]
sys.argv = ["run_experiment.py",
            "--config", "config/config_cifar100_resnet8.yaml"] + _extra

from run_experiment import main

if __name__ == "__main__":
    main()

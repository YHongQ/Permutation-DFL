# gen_e2e_configs.py
"""生成端到端验证实验组配置 (仅覆盖 config_default.yaml 已有字段).

每个组合一份配置: <dataset>_<model>, 统一 num_round=2 / num_local_epoch=1 /
record_train_finish_interval=1 / sim_time_limit=240 / method=none /
algorithm=dfedavg / 10 客户端 / seed=414.

用法 (experiment 目录下):
    python config_e2e/gen_e2e_configs.py
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

# (dataset, model, 说明)
COMBOS = [
    ("CIFAR10", "AlexCifarNet", "现有基线回归"),
    ("CIFAR100", "AlexCifarNet", "100 类 (num_classes 参数化)"),
    ("CIFAR10", "ResNet18", "torchvision 模型族"),
    ("EMNIST", "LeNet", "28×28 灰度 + 26 类 + 标签重映射"),
    ("FashionMNIST", "LeNet", "28×28 灰度"),
    ("QMNIST", "LeNet", "zip 自动准备 + (N,8) 标签适配"),
    ("SVHN", "AlexCifarNet", "mat 加载 + 10→0 标签"),
]

TEMPLATE = """# ======================================================================
# 端到端验证: {dataset} + {model} ({note})
# ======================================================================
# 由 config_e2e/gen_e2e_configs.py 生成; 仅覆盖 config_default.yaml 已有字段.
system:
  num_client: 10
  num_local_class: -1
  non_iid_alpha: 0.4
  dataset: "{dataset}"
  model: "{model}"
  i_seed: 414
  num_round: 2
  deadline_hours: 0
  sim_time_limit: 240
  res_root: "results"
  connected_matrix_density: 0.2
  record_train_finish_interval: 1
  device: "cuda:1"
  data_dir: "/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/data"
  topology_type: "exp"
  Compute_LevelRate: {{"Low": 0.2, "Medium": 0.5, "High": 0.3}}

client:
  lr: 0.01
  batch_size: 128
  num_local_epoch: 1
  momentum: 0.9
  aggregation_weight: "total"

experiment:
  test_mode: false
  shared_init: false

client_level_ratio:
  Low: 0.3
  Medium: 0.5
  High: 0.2

analysis:
  barrier: false
  align: false

subset_construct:
  enabled: false
pan:
  enabled: false
method:
  name: "none"

algorithm: "dfedavg"
"""


def main():
    for dataset, model, note in COMBOS:
        fname = f"config_e2e_{dataset.lower()}_{model.lower()}.yaml"
        path = os.path.join(HERE, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(TEMPLATE.format(dataset=dataset, model=model, note=note))
        print(f"生成: {path}")


if __name__ == "__main__":
    main()

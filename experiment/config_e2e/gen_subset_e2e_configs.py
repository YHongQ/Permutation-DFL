# gen_subset_e2e_configs.py
"""生成"新数据集 + subset 子集方法"的端到端验证配置 (用户补充的第 7 步).

验证点:
  1) subset 筛选在新数据集/新模型上完整跑通 (PM 筛选依赖模型
     forward_with_features, LeNet/AlexCifarNet(100) 均已实现);
  2) 估计训练时间对应不使用子集应该更低:
     T_train ∝ D(t)·E·C/f, D(t)=N·ρ(t) < N (t∈[1,T)), 故
     "训练时间估算 | N=D(t)" 日志中的 N 与耗时均应小于同数据集的
     非 subset 运行 (对比 config_e2e_* 无 subset 运行的同客户端日志).

用法 (experiment 目录下):
    python config_e2e/gen_subset_e2e_configs.py
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

COMBOS = [
    ("EMNIST", "LeNet"),
    ("FashionMNIST", "LeNet"),
    ("CIFAR100", "AlexCifarNet"),
]

TEMPLATE = """# ======================================================================
# 子集方法验证: {dataset} + {model} + subset (PM 筛选)
# ======================================================================
# 由 config_e2e/gen_subset_e2e_configs.py 生成; 仅覆盖已有字段.
# 与 config_e2e_{tag}.yaml 同参数, 唯一差异: method.name="subset".
system:
  num_client: 10
  num_local_class: -1
  non_iid_alpha: 0.4
  dataset: "{dataset}"
  model: "{model}"
  i_seed: 414
  num_round: 4
  deadline_hours: 0
  sim_time_limit: 300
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
  name: "subset"

algorithm: "dfedavg"
"""


def main():
    for dataset, model in COMBOS:
        tag = f"{dataset.lower()}_{model.lower()}"
        fname = f"config_e2e_subset_{tag}.yaml"
        path = os.path.join(HERE, fname)
        with open(path, "w", encoding="utf-8") as f:
            f.write(TEMPLATE.format(dataset=dataset, model=model, tag=tag))
        print(f"生成: {path}")


if __name__ == "__main__":
    main()

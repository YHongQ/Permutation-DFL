"""生成最小化合成 CIFAR10 数据集 (用于冒烟测试).

在 data/ 下创建 cifar-10-batches-py 目录, 包含:
  - data_batch_1 ~ data_batch_5 (每批 20 样本, 共 100 训练样本)
  - test_batch (20 测试样本)
  - batches.meta (类别元数据)

数据格式与官方 CIFAR10 一致, 可被 torchvision.datasets.CIFAR10 直接加载.
"""
import os
import pickle
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data", "cifar-10-batches-py")
NUM_TRAIN_PER_BATCH = 20
NUM_TEST = 20
IMG_SIZE = 32 * 32 * 3  # 3072

LABEL_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def make_batch(num_samples: int, batch_label: str) -> dict:
    data = (np.random.rand(num_samples, IMG_SIZE) * 255).astype(np.uint8)
    labels = list(np.random.randint(0, 10, size=num_samples))
    filenames = [f"syn_{i}.png" for i in range(num_samples)]
    return {
        "data": data,
        "labels": labels,
        "filenames": filenames,
        "batch_label": batch_label,
    }


def make_meta() -> dict:
    return {
        "num_cases_per_batch": NUM_TRAIN_PER_BATCH,
        "label_names": LABEL_NAMES,
        "num_vis": IMG_SIZE,
    }


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    rng = np.random.RandomState(42)
    np.random.seed(42)

    for i in range(1, 6):
        batch = make_batch(NUM_TRAIN_PER_BATCH, f"training batch {i} of 5")
        path = os.path.join(DATA_DIR, f"data_batch_{i}")
        with open(path, "wb") as f:
            pickle.dump(batch, f)

    test_batch = make_batch(NUM_TEST, "testing batch 1 of 1")
    with open(os.path.join(DATA_DIR, "test_batch"), "wb") as f:
        pickle.dump(test_batch, f)

    with open(os.path.join(DATA_DIR, "batches.meta"), "wb") as f:
        pickle.dump(make_meta(), f)

    print(f"合成 CIFAR10 数据集已生成: {DATA_DIR}")
    print(f"  训练样本: {NUM_TRAIN_PER_BATCH * 5}")
    print(f"  测试样本: {NUM_TEST}")


if __name__ == "__main__":
    main()

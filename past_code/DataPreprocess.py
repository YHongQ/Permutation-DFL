import torch
from tqdm import tqdm
from torch.utils.data import Subset
import os
import sys
import PIL
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import dirichlet
import sys
import os 
sys.path.append(os.path.join(os.path.dirname(__file__), '../main_branch'))
from utils import Set_ClientName, Get_ClientID , load_data



class divide_data(object):
    def __init__(self, num_client=1, num_local_class=-1, dataset_name='MNIST', i_seed=0,SaveDir = 'Figs/Divide_data_distribution'):
        """
        初始化数据划分类，设置客户端数量、本地类别数量、数据集名称、随机种子和保存目录。
        Args:
            num_client (int): 客户端数量，默认为1
            num_local_class (int): 每个客户端本地类别数量，默认为10
            dataset_name (str): 数据集名称，支持load_data函数中的所有数据集
            i_seed (int): 随机种子，用于保证划分结果的可重复性，默认为0
            SaveDir (str): 中间结果保存目录
        """
        self.num_client = num_client
        self.num_local_class = num_local_class
        self.dataset_name = dataset_name
        self.dataset_classes = None # 数据集的类别数量
        print(self.dataset_name)
        self.i_seed = i_seed
        self.SaveDir = SaveDir
        if not os.path.exists(self.SaveDir):
            os.makedirs(self.SaveDir)

        self.trainset_config = None
        self.testset = None
        self.Is_dirichlet = None
        self.non_iid_alpha = -1

    def divide_data_dirichlet(self, non_iid_alpha=0.5, min_samples_per_client=10):
        """
        使用狄利克雷分布进行非独立同分布（Non-IID）数据划分
        该方法通过狄利克雷分布为每个类别生成客户端间的数据分布比例，能够精确控制数据异质性程度。
        当alpha较小时，数据分布更不均匀（高度Non-IID）；当alpha较大时，数据分布更均匀（接近IID）。
        Args:
            num_client (int): 客户端数量，默认为1
            alpha (float): 狄利克雷分布的浓度参数，控制数据分布的异质性程度
                        - alpha → 0: 高度Non-IID（每个客户端只包含少数类别的数据）
                        - alpha → ∞: 接近IID（数据均匀分布）
                        - 常用值: 0.1（高度Non-IID）, 0.5（中等Non-IID）, 1.0（轻度Non-IID）
            dataset_name (str): 数据集名称，支持load_data函数中的所有数据集
            i_seed (int): 随机种子，用于保证划分结果的可重复性，默认为0
            min_samples_per_client (int): 每个客户端的最小样本数，防止数据过少，默认为10
        
        Returns:
            tuple: 包含两个元素的元组
                - trainset_config (dict): 训练集配置字典，包含以下键：
                    - 'ClientName': 客户端ID列表
                    - 'ClientData': 每个客户端对应的数据子集字典
                    - 'ClientDataSamples': 每个客户端的数据样本数量列表
                    - 'ClientClassDistribution': 每个客户端的类别分布矩阵（客户端×类别）
                - testset: 完整的测试数据集
        
        Raises:
            AssertionError: 如果alpha <= 0 或 min_samples_per_client < 1
        
        算法原理：
        1. 对每个类别，从狄利克雷分布中采样得到客户端间的数据分配比例
        2. 根据比例将每个类别的数据分配给不同的客户端
        3. 确保每个客户端获得足够的数据样本
        4. 记录详细的类别分布信息用于分析
        """
        # 参数验证
        assert non_iid_alpha > 0, "Dilikeli alpha coef must higher 0"
        
        # 设置随机种子以保证结果可重复
        torch.manual_seed(self.i_seed)
        np.random.seed(self.i_seed)
        
        # 加载数据集
        trainset, testset, len_classes = load_data(self.dataset_name, download=True)
        num_classes = len_classes
        
        # 初始化配置字典
        trainset_config = {
            'ClientName': [],                    # 存储客户端ID列表
            'ClientData': {},               # 存储每个客户端的数据子集
            'ClientDataSamples': [],              # 存储每个客户端的数据样本数量
            'ClientClassDistribution': np.zeros((self.num_client, num_classes))  # 类别分布矩阵
        }
        
        # 为每个客户端生成客户端ID
        client_ids = [Set_ClientName(i) for i in range(self.num_client)]
        trainset_config['ClientName'] = client_ids
        
        # 初始化每个客户端的数据索引列表
        client_data_indices = [[] for _ in range(self.num_client)]
        
        # 对每个类别进行数据分配
        for class_idx in range(num_classes):
            # 获取当前类别的所有数据索引
            class_indices = torch.nonzero(trainset.targets == class_idx).squeeze()
            num_samples_in_class = len(class_indices)
            
            # 如果当前类别没有数据，跳过
            if num_samples_in_class == 0:
                continue
                
            # 随机打乱当前类别的数据索引
            shuffled_indices = class_indices[torch.randperm(num_samples_in_class)]
            
            # 从狄利克雷分布中采样客户端分配比例
            # 使用alpha * num_client确保分布足够分散
            proportions = dirichlet.rvs([non_iid_alpha] * self.num_client, random_state=self.i_seed + class_idx)[0]
            
            # 计算每个客户端应该分配的数据数量
            client_sample_counts = (proportions * num_samples_in_class).astype(int)
            
            # 处理由于取整导致的样本数不足问题
            total_allocated = np.sum(client_sample_counts)
            remaining_samples = num_samples_in_class - total_allocated
            
            # 将剩余的样本分配给比例最大的客户端
            if remaining_samples > 0:
                max_client_idx = np.argmax(proportions)
                client_sample_counts[max_client_idx] += remaining_samples
            
            # 确保每个客户端至少获得min_samples_per_client个样本（如果可能）
            for client_idx in range(self.num_client):
                if client_sample_counts[client_idx] < min_samples_per_client and num_samples_in_class >= min_samples_per_client:
                    # 从其他客户端借用样本（如果可能）
                    needed = min_samples_per_client - client_sample_counts[client_idx]
                    for other_client in range(self.num_client):
                        if other_client != client_idx and client_sample_counts[other_client] > needed + min_samples_per_client:
                            client_sample_counts[other_client] -= needed
                            client_sample_counts[client_idx] += needed
                            break
            
            # 记录类别分布信息
            for client_idx in range(self.num_client):
                trainset_config['ClientClassDistribution'][client_idx, class_idx] = client_sample_counts[client_idx]
            
            # 分配数据给各个客户端
            start_idx = 0
            for client_idx in range(self.num_client):
                end_idx = start_idx + client_sample_counts[client_idx]
                if client_sample_counts[client_idx] > 0:
                    client_data_indices[client_idx].extend(shuffled_indices[start_idx:end_idx].tolist())
                start_idx = end_idx
        
        # 创建每个客户端的数据子集
        for client_idx, client_id in enumerate(client_ids):
            if len(client_data_indices[client_idx]) > 0:
                # 随机打乱客户端内的数据顺序
                np.random.shuffle(client_data_indices[client_idx])
                user_data = Subset(trainset, client_data_indices[client_idx])
                trainset_config['ClientData'][client_id] = user_data
                trainset_config['ClientDataSamples'].append(len(client_data_indices[client_idx]))
            else:
                # 如果客户端没有数据，创建空数据集
                trainset_config['ClientData'][client_id] = Subset(trainset, [])
                trainset_config['ClientDataSamples'].append(0)

        self.trainset_config = trainset_config
        self.testset = testset    
        self.Is_dirichlet = True
        self.non_iid_alpha = non_iid_alpha
        self.dataset_classes = num_classes

        return trainset_config, testset
    
    def divide_data_orignal(self):
        """ 
        Args:
            num_client (int): 客户端数量，默认为1
            num_local_class (int): 每个客户端包含的类别数量，默认为10
                            如果设置为-1，则每个客户端包含所有类别（IID划分）
            dataset_name (str): 数据集名称，支持load_data函数中的所有数据集
            i_seed (int): 随机种子，用于保证划分结果的可重复性，默认为0
        Returns:
            tuple: 包含两个元素的元组
                - trainset_config (dict): 训练集配置字典，包含以下键：
                    - 'users': 客户端ID列表
                    - 'user_data': 每个客户端对应的数据子集字典
                    - 'num_samples': 每个客户端的数据样本数量
                - testset: 完整的测试数据集
        
        Raises:
            AssertionError: 如果num_local_class大于总类别数或小于等于0
        """
        
        # 设置随机种子以保证结果可重复
        torch.manual_seed(self.i_seed)
        trainset, testset, len_classes = load_data(self.dataset_name, download=True)

        # 获取总类别数并处理num_local_class参数
        num_classes = len_classes
        if self.num_local_class == -1:
            self.num_local_class = num_classes  # -1表示使用所有类别（IID划分）
        
        # 参数验证：每个客户端的类别数不能超过总类别数
        assert 0 < self.num_local_class <= num_classes, "number of local class should smaller than global number of class"

        # 初始化配置字典
        trainset_config = {
            'ClientName': [],                    # 存储客户端ID列表
            'ClientData': {},               # 存储每个客户端的数据子集
            'ClientDataSamples': [],              # 存储每个客户端的数据样本数量
            'ClientClassDistribution': np.zeros((self.num_client, num_classes))  # 类别分布矩阵
        }
        
        
        # 初始化配置变量
        config_division = {}  # 记录每个类别需要被划分给多少个客户端
        config_class = {}     # 记录每个客户端分配到的类别列表
        config_data = {}      # 记录每个类别的数据划分情况：config_data[cls] = [当前指针位置, [划分结果列表]]

        # 第一步：为每个客户端分配类别
        for i in range(self.num_client):
            # 生成客户端ID，格式为f_00000, f_00001, ...
            client_id = Set_ClientName(i)
            config_class[client_id] = []
            
            # 为当前客户端分配num_local_class个连续类别
            for j in range(self.num_local_class):
                # 计算分配的类别编号（采用循环分配策略）
                cls = (i + j) % num_classes
                
                # 更新类别划分计数
                if cls not in config_division:
                    config_division[cls] = 1  # 第一次出现，初始化计数为1
                    config_data[cls] = [0, []]  # 初始化类别数据配置：[指针位置, 划分结果列表]
                else:
                    config_division[cls] += 1  # 增加计数
                    
                # 将类别添加到当前客户端的类别列表中
                config_class[client_id].append(cls)

        # 第二步：对每个类别的数据进行划分
        for cls in config_division.keys():
            # 获取当前类别的所有数据索引
            indexes = torch.nonzero(trainset.targets == cls)
            num_datapoint = indexes.shape[0]  # 当前类别的总样本数
            
            # 如果当前类别没有数据，跳过
            if num_datapoint == 0:
                continue
                
            # 随机打乱数据索引（保证划分的随机性）
            indexes = indexes[torch.randperm(num_datapoint)]
            
            # 计算每个划分部分的大小
            num_partition = num_datapoint // config_division[cls]
            
            # 将数据划分为config_division[cls]个部分
            for i_partition in range(config_division[cls]):
                if i_partition == config_division[cls] - 1:
                    # 最后一个划分：包含剩余的所有数据（处理不能整除的情况）
                    partition_data = indexes[i_partition * num_partition:]
                else:
                    # 普通划分：均匀分配数据
                    partition_data = indexes[i_partition * num_partition: (i_partition + 1) * num_partition]
                
                # 将划分结果添加到配置中
                config_data[cls][1].append(partition_data)

        # 第三步：为每个客户端组装数据
        for user in tqdm(config_class.keys(), desc="分配客户端数据"):
            user_data_indexes = torch.tensor([])  # 初始化当前客户端的数据索引
            
            # 遍历当前客户端分配到的所有类别
            for cls in config_class[user]:
                # 获取当前类别分配给当前客户端的数据部分
                user_data_index = config_data[cls][1][config_data[cls][0]]
                # 合并数据索引
                user_data_indexes = torch.cat((user_data_indexes, user_data_index))
                # 移动指针到下一个划分部分
                config_data[cls][0] += 1
            
            # 处理索引格式：去除多余维度并转换为列表
            if user_data_indexes.dim() > 0:
                user_data_indexes = user_data_indexes.squeeze()
            user_data_indexes = user_data_indexes.int().tolist()
            
            # 如果user_data_indexes是单个值，转换为列表
            if not isinstance(user_data_indexes, list):
                user_data_indexes = [user_data_indexes]
            
            # 创建数据子集
            user_data = Subset(trainset, user_data_indexes)
            
            # 更新配置字典
            trainset_config['ClientName'].append(user)
            trainset_config['ClientData'][user] = user_data
            trainset_config['ClientDataSamples'].append(len(user_data))  # 修复：使用append而不是赋值
            
            # 更新类别分布矩阵 - 正确计算每个类别的样本数量
            client_idx = int(user[2:])
            for cls in config_class[user]:
                # 计算当前客户端在当前类别中的样本数量
                cls_indices = [idx for idx in user_data_indexes if trainset.targets[idx] == cls]
                trainset_config['ClientClassDistribution'][client_idx, cls] = len(cls_indices)

        self.trainset_config = trainset_config
        self.testset = testset
        self.Is_dirichlet = False
        self.non_iid_alpha = -1
        self.dataset_classes = num_classes

        # 返回划分结果
        return trainset_config, testset
    
    def visualize_distribution(self, SaveName="Distribution", Show=False):
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        # 检查是否有类别分布数据
        if self.trainset_config is None or 'ClientClassDistribution' not in self.trainset_config:
            print("Warning: No class distribution data available.")
            return
        
        class_distribution = self.trainset_config['ClientClassDistribution']
        
        # 检查数据是否为空
        if class_distribution.size == 0 or np.sum(class_distribution) == 0:
            print("Warning: Class distribution is empty.")
            return
        
        # 创建热图显示类别分布
        plt.figure(figsize=(max(12, class_distribution.shape[1]//2), max(8, class_distribution.shape[0]//3)))
        
        # 使用更好的颜色映射和格式
        ax = sns.heatmap(class_distribution, 
                        cmap='YlOrRd', 
                        xticklabels=range(class_distribution.shape[1]),
                        annot=True,
                        annot_kws={'size': 8, 'color': 'black'},  # 数值样式
                        yticklabels=[f'Client {i}' for i in range(class_distribution.shape[0])])
        
        # 设置标题和标签
        if self.Is_dirichlet:
            plt.title(f"Class Distribution - {self.dataset_name} (Dirichlet, α={self.non_iid_alpha})", fontsize=14, pad=20)
        else:
            plt.title(f"Class Distribution - {self.dataset_name} (IID)", fontsize=14, pad=20)
        
        plt.xlabel('Class Index', fontsize=12)
        plt.ylabel('Client Index', fontsize=12)
        
        # 调整标签方向避免重叠
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # 保存热图
        if self.Is_dirichlet:
            heatmap_path = os.path.join(self.SaveDir, f"{SaveName}_Dirichlet_{self.non_iid_alpha}.png")
        else:
            heatmap_path = os.path.join(self.SaveDir, f"{SaveName}.png")
        
        plt.tight_layout()
        plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
        print(f"Heatmap saved to: {heatmap_path}")
        
        if Show:
            plt.show()
        else:
            plt.close()
        
        # 创建堆积柱状图统计分布情况
        plt.figure(figsize=(12, 8))
        
        # 计算每个客户端的类别样本数量总和
        total_samples_per_client = class_distribution.sum(axis=1)

        x_positions = np.arange(len(total_samples_per_client))
        bottom = np.zeros(len(total_samples_per_client))
        
        # 为每个类别创建堆积条
        for class_idx in range(class_distribution.shape[1]):
            class_samples = class_distribution[:, class_idx]
            plt.bar(x_positions, class_samples, bottom=bottom, 
                    label=f'Class {class_idx}', alpha=0.7)
            bottom += class_samples
        
        plt.title(f"Class Distribution per Client - {self.dataset_name} (Dirichlet, α={self.non_iid_alpha})", fontsize=14)
        plt.xlabel('Client Index', fontsize=12)
        plt.ylabel('Number of Samples', fontsize=12)
        plt.xticks(x_positions, [f'Client {i}' for i in x_positions], rotation=45)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        
        # 保存堆积柱状图
        if self.Is_dirichlet:
            barplot_path = os.path.join(self.SaveDir, f"{SaveName}_Bar_Dirichlet_{self.non_iid_alpha}.png")
        else:
            barplot_path = os.path.join(self.SaveDir, f"{SaveName}_Bar.png")
        
        plt.savefig(barplot_path, dpi=300, bbox_inches='tight')
        print(f"Bar plot saved to: {barplot_path}")
        
        if Show:
            plt.show()
        else:
            plt.close()
        
    def Save_Clients_distribution_Excel(self, SaveName = "Clients_class_distribution"):
        import pandas as pd
        # 检查是否有类别分布数据
        if self.trainset_config is None or 'ClientClassDistribution' not in self.trainset_config:
            print("Warning: No class distribution data available.")
            return
        
        # 转换为DataFrame，添加有意义的索引和列名
        df = pd.DataFrame(self.trainset_config['ClientClassDistribution'])
        df.index = [f'Client_{i}' for i in range(len(df))]
        df.columns = [f'Class_{i}' for i in range(len(df.columns))]
        
        # 添加汇总行和列
        df['Total_Samples'] = df.sum(axis=1)
        total_row = df.sum(axis=0)
        total_row.name = 'Total_All_Clients'
        df = pd.concat([df, pd.DataFrame([total_row])])
        
        # 保存为Excel文件
        if self.Is_dirichlet:
            filename = os.path.join(self.SaveDir, f"{SaveName}_Dirichlet_{self.non_iid_alpha}.xlsx")
        else:
            filename = os.path.join(self.SaveDir, f"{SaveName}.xlsx")
        
        df.to_excel(filename, index=True)
        print(f"Clients class distribution saved to: {filename}")



# 在main函数中添加测试代码
if __name__ == "__main__":
    # # 测试代码：对多个数据集进行狄利克雷分布划分测试
    dataset_name_list = [ 'CIFAR10'] # "EMNIST","FashionMNIST" , , 'QMNIST', 'SVHN', 'CIFAR100'
    for dataset_name in dataset_name_list:
        dvi_data = divide_data(num_client=30, num_local_class=-1, dataset_name=dataset_name, i_seed=23)
        train_config,test_set = dvi_data.divide_data_dirichlet(0.5)
        dvi_data.visualize_distribution()
        dvi_data.Save_Clients_distribution_Excel()


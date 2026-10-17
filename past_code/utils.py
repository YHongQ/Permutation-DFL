
import torch
import torchvision
import torchvision.transforms as transforms
from tqdm import tqdm
from torch.utils.data import Subset, DataLoader
import os
import PIL
import yaml
import argparse
import pickle 
import time 

def assign_dataset(dataset_name):
    """
    Assign the parameters to a dataset
    :param dataset_name: Dataset name
    :return: num_class: Number of classes in the dataset
    :return: image_dim: Image dimensions
    :return: image_channel: Number of image channels
    """
    num_class = -1
    image_dim = -1
    image_channel = -1

    if dataset_name == 'MNIST':
        num_class = 10
        image_dim = 28
        image_channel = 1

    elif dataset_name == 'FashionMNIST':
        num_class = 10
        image_dim = 28
        image_channel = 1

    elif dataset_name == 'EMNIST':
        num_class = 27
        image_dim = 28
        image_channel = 1

    elif dataset_name == 'CIFAR10':

        num_class = 10
        image_dim = 32
        image_channel = 3

    elif dataset_name == 'CIFAR100':

        num_class = 100
        image_dim = 32
        image_channel = 3

    elif dataset_name == 'SVHN':

        num_class = 10
        image_dim = 32
        image_channel = 3

    elif dataset_name == 'IMAGENET':

        num_class = 200
        image_dim = 64
        image_channel = 3

    return num_class, image_dim, image_channel

def load_data(name, root='/home/yanhongqiang/Code/data/', download=True):

    data_dict = ['MNIST', 'EMNIST', 'FashionMNIST', 'CelebA', 'CIFAR10', 'QMNIST', 'SVHN', "IMAGENET", 'CIFAR100']
    assert name in data_dict, "The dataset is not present"  # 检查数据集名称是否有效
    if not os.path.exists(root):
        os.makedirs(root, exist_ok=True)

    if name == 'MNIST':
        # 数据预处理流程：转换为张量 + 标准化
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # MNIST标准化参数
        ])
        trainset = torchvision.datasets.MNIST(root=root, train=True, download=download, transform=transform)
        testset = torchvision.datasets.MNIST(root=root, train=False, download=download, transform=transform)

    # EMNIST数据集：扩展MNIST（字母识别）
    elif name == 'EMNIST':
        # byclass, bymerge, balanced, letters, digits, mnist
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # 使用MNIST标准化参数
        ])
        # 使用letters分割（字母识别任务）
        trainset = torchvision.datasets.EMNIST(root=root, train=True, split='letters', download=download, transform=transform)
        testset = torchvision.datasets.EMNIST(root=root, train=False, split='letters', download=download, transform=transform)

    # FashionMNIST数据集：时尚物品识别
    elif name == 'FashionMNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))  # 简单标准化
        ])
        trainset = torchvision.datasets.FashionMNIST(root=root, train=True, download=download, transform=transform)
        testset = torchvision.datasets.FashionMNIST(root=root, train=False, download=download, transform=transform)

    # CelebA数据集：名人面部识别
    elif name == 'CelebA':
        # 注释：可能因Google Drive问题无法加载，建议工作日重试
        target_transform = transforms.Compose([transforms.ToTensor()])
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # RGB三通道标准化
        ])
        trainset = torchvision.datasets.CelebA(root=root, split='train', target_type=list, download=True, transform=transform, target_transform=target_transform)
        testset = torchvision.datasets.CelebA(root=root, split='test', target_type=list, download=True, transform=transform, target_transform=target_transform)

    # CIFAR10数据集：10类物体识别
    elif name == 'CIFAR10':
        transform = transforms.Compose([
            transforms.ToTensor(), 
            transforms.Normalize(mean=[0.4914, 0.4822, 0.4465], std=[0.2023, 0.1994, 0.2010])  # CIFAR10标准化参数
        ])
        trainset = torchvision.datasets.CIFAR10(root=root, train=True, download=download, transform=transform)
        testset = torchvision.datasets.CIFAR10(root=root, train=False, download=download, transform=transform)
        # 将标签转换为张量格式
        trainset.targets = torch.Tensor(trainset.targets)
        testset.targets = torch.Tensor(testset.targets)

    # CIFAR100数据集：100类物体识别
    elif name == 'CIFAR100':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # 简单标准化
        ])
        trainset = torchvision.datasets.CIFAR100(root=root, train=True, transform=transform, download=True)
        testset = torchvision.datasets.CIFAR100(root=root, train=False, transform=transform, download=True)
        trainset.targets = torch.Tensor(trainset.targets)
        testset.targets = torch.Tensor(testset.targets)

    # QMNIST数据集：QMNIST数据集
    elif name == 'QMNIST':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # 使用MNIST标准化参数
        ])
        trainset = torchvision.datasets.QMNIST(root=root, what='train', compat=True, download=download, transform=transform)
        testset = torchvision.datasets.QMNIST(root=root, what='test', compat=True, download=download, transform=transform)

    # SVHN数据集：街景门牌号识别
    elif name == 'SVHN':
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))  # 使用MNIST标准化参数
        ])
        trainset = torchvision.datasets.SVHN(root=root, split='train', download=download, transform=transform)
        testset = torchvision.datasets.SVHN(root=root, split='test', download=download, transform=transform)
        # SVHN使用labels属性而非targets
        trainset.targets = torch.Tensor(trainset.labels)
        testset.targets = torch.Tensor(testset.labels)

    # IMAGENET数据集：大规模图像识别（使用tiny版本）
    elif name == 'IMAGENET':
        # 训练集数据增强：颜色抖动 + 水平翻转 + 随机旋转
        train_val_transform = transforms.Compose([
            transforms.ColorJitter(hue=.05, saturation=.05),  # 颜色抖动增强
            transforms.RandomHorizontalFlip(),                 # 随机水平翻转
            transforms.RandomRotation(20, resample=PIL.Image.BILINEAR),  # 随机旋转
            transforms.ToTensor(),
        ])
        # 测试集只进行颜色抖动
        test_transform = transforms.Compose([
            transforms.ColorJitter(hue=.05, saturation=.05),
            transforms.ToTensor(),
        ])
        # 使用ImageFolder加载自定义目录结构的数据
        trainset = torchvision.datasets.ImageFolder(root='./data/tiny-imagenet-200/train', transform=train_val_transform)
        testset = torchvision.datasets.ImageFolder(root='./data/tiny-imagenet-200/val', transform=test_transform)
        trainset.targets = torch.Tensor(trainset.targets)
        testset.targets = torch.Tensor(testset.targets)

    # 各类数据集的类别数量映射字典
    len_classes_dict = {
        'MNIST': 10,           # 10个数字类别
        'EMNIST': 26,          # 26个字母类别（letters分割）
        'FashionMNIST': 10,    # 10个时尚物品类别
        'CelebA': 0,           # CelebA无固定类别（属性识别）
        'CIFAR10': 10,         # 10个物体类别
        'QMNIST': 10,          # 10个数字类别
        'SVHN': 10,            # 10个数字类别（0-9）
        'IMAGENET': 200,       # 200个物体类别（tiny版本）
        'CIFAR100': 100        # 100个物体类别
    }

    # 获取当前数据集的类别数量
    len_classes = len_classes_dict[name]
    
    # 返回训练集、测试集和类别数量
    return trainset, testset, len_classes
    

def Set_ClientName(index):
    """
    Set the client name
    :param index: Client index
    :return: Client name
    """
    ClientName = 'Client{0:05d}'.format(index)
    return ClientName

def Get_ClientID(name):
    """
    Get the client index from the client name
    :param name: Client name
    :return: Client index
    """
    index = int(name.split('Client')[-1])
    return index





def MakeOutDir(res_root,dataset_name,model_name):
    # OutputDir Set
    if os.path.exists(res_root) == False:
        os.makedirs(res_root)
    OutputDirName = f"{dataset_name}_{model_name}_{time.strftime('%Y%m%d_%H%M%S', time.localtime())}"
    OutputDir = os.path.join(res_root,OutputDirName)
    
    if os.path.exists(OutputDir) == False:
        os.makedirs(OutputDir)
    print(f"输出目录已创建: {OutputDir}")
    return OutputDir


if __name__ == '__main__':
    ClientName = Set_ClientName(100)
    print(ClientName)
    ClientID = Get_ClientID(ClientName)
    print(ClientID)

    # MakeOutDir('Output','MNIST','FedAvg')

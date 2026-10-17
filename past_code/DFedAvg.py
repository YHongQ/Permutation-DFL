# from torch.utils.data import DataLoader

# import copy 
# import sys
# import os
# sys.path.append(os.path.join(os.path.dirname(__file__), '../models'))
# sys.path.append(os.path.join(os.path.dirname(__file__), '../Client'))
# sys.path.append(os.path.join(os.path.dirname(__file__), '../utils'))
# from models import init_model
# from typing import List
# from main_branch.client import Client
# from main_branch.Communication import CommunicationSimulator
# from main_branch.utils import assign_dataset


# #DFedAvg  根据其收到的模型本地模型进行聚合
# def DFedAvg(client : Client):
#     """
#     DFedAvg  根据其收到的模型本地模型进行聚合
#     :param client: 客户端
#     :return: NeighborArray, List[NeighborInfo] 符合要求的邻居数组,取出的同时更新了历史仓库
#     """

#     clientmodelName = client.GetClientModelName()
#     clientDatasetName = client.GetClientDatasetName()
#     num_class, image_dim, image_channel = assign_dataset(clientDatasetName)

#     AggModel = init_model(clientmodelName, num_class, image_channel)
#     device = client.GetClientDevice()
#     AggModel.to(device)


#     # 获取符合要求的邻居发来的模型
#     neighborArray = client.GetValidNeighborInfo(client.GetClientLocalStartTime())
   


#     clientModel = client.GetClientModel()
#     clientTrainsetSize = client.GetClientTrainsetSize()

#     # DFedAvg聚合模型
#     ModelArray = [clientModel.state_dict()] # 模型数组
#     trainsetSizeArray = [clientTrainsetSize] # 训练集大小数组
#     for neighbor in neighborArray:
#         ModelArray.append(neighbor.Model.state_dict())
#         trainsetSizeArray.append(neighbor.DataNum)
#     # 总样本数
#     totalTrainsetSize = sum(trainsetSizeArray)

#     # 创建新的状态字典来存储聚合结果
#     agg_state_dict = AggModel.state_dict()
#     for key in agg_state_dict.keys():
#         agg_state_dict[key] = sum([ModelArray[i][key] * trainsetSizeArray[i] / totalTrainsetSize for i in range(len(ModelArray))])
    
#     # 加载聚合后的状态字典到模型
#     AggModel.load_state_dict(agg_state_dict)

#     # 更新客户端模型
#     client.UpdateModel(clientmodelName, AggModel)


#     return neighborArray




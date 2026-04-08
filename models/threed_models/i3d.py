import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import NoNorm

from .utilityNet import I3Du, resnet101
from .budgetNet import I3Db
from .degradNet import Anonymizer_constructor, BDQ_constructor
# from .unet_model import Anonymizer_constructor

def anony():
    model_degrad =  Anonymizer_constructor()
    return [model_degrad]

def i3d(num_classes, dropout, without_t_stride, pooling_method, **kwargs):
    model_degrad =  Anonymizer_constructor()
    model_utility = I3Du()   # 用于对抗训练的
    model_budget = I3Db()   # 用于对抗训练的

    model_utility1 = resnet101() # 用于验证的
    model_budget1 = I3Db() # 用于验证的

    return [model_degrad, model_utility, model_budget, model_utility1, model_budget1] 


# def i3dDownsample(num_classes, dropout, without_t_stride, pooling_method, **kwargs):
#     model_degrad =  Downsample_constructor()
#     model_utility = I3Du()   # 用于对抗训练的
#     model_budget = I3Db()   # 用于对抗训练的

#     model_utility1 = I3Du() # 用于验证的
#     model_budget1 = I3Db() # 用于验证的

#     return [model_degrad, model_utility, model_budget, model_utility1, model_budget1] 

def i3dBDQ(num_classes, dropout, without_t_stride, pooling_method, **kwargs):
    model_degrad =  BDQ_constructor()
    model_utility = I3Du()   # 用于对抗训练的
    model_budget = I3Db()   # 用于对抗训练的

    model_utility1 = I3Du() # 用于验证的
    model_budget1 = I3Db() # 用于验证的

    return [model_degrad, model_utility, model_budget, model_utility1, model_budget1] 







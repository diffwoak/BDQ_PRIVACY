from unet_model import Anonymizer_constructor
import torch
import torch.nn as nn
import torch.nn.functional as F



x=torch.rand(6,48,224,224)

model = Anonymizer_constructor()

y = model(x)

# print(y.shape)
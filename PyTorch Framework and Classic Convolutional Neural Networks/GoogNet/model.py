import torch
from torch import nn
from torchsummary import summary

class Inception(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.ReLU = nn.
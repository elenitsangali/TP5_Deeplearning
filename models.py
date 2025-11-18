import torch
from torch import nn


class FC(nn.Module):
    def __init__(self):
        super(FC, self).__init__()
        self.fc1 = nn.Linear(3 * 32 * 32, 10)
    
    def forward(self, x):
        x = x.view(-1, 3 * 32 * 32)
        x = self.fc1(x)
        return x

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        ### To do 4
        self.activation = nn.ReLU()
        self.layer1 = nn.Conv2d(3, 32, kernel_size = 3, padding = 1)
        self.layer2 = nn.Conv2d(32, 64, kernel_size = 3, padding = 1)
        self.layer3 = nn.Conv2d(64, 128, kernel_size = 3, padding = 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.lc1 = nn.Linear(128*4*4, 512)
        self.lc2 = nn.Linear(512, 10)
        

    def forward(self, x):
        x = self.pool(self.activation(self.layer1(x)))
        x = self.pool(self.activation(self.layer2(x)))
        x = self.pool(self.activation(self.layer3(x)))

        x = x.view(x.size(0), -1)
        x = self.activation(self.lc1(x))
        x = self.lc2(x)
        return x 


class ResNet18(nn.Module):
    def __init__(self):
        super(ResNet18, self).__init__()
        self.resnet = torch.hub.load('pytorch/vision:v0.10.0', 'resnet18', pretrained=True)
        ## To do 7
        self.resnet.fc = nn.Linear(512, 10)
        

    def forward(self, x):
        return self.resnet(x)




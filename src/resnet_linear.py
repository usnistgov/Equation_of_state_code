# NIST-developed software is provided by NIST as a public service. You may use, copy and distribute copies of the software in any medium, provided that you keep intact this entire notice. You may improve, modify and create derivative works of the software or any portion of the software, and you may copy and distribute such modifications or works. Modified works should carry a notice stating that you changed the software and should note the date and nature of any such change. Please explicitly acknowledge the National Institute of Standards and Technology as the source of the software.

# NIST-developed software is expressly provided "AS IS." NIST MAKES NO WARRANTY OF ANY KIND, EXPRESS, IMPLIED, IN FACT OR ARISING BY OPERATION OF LAW, INCLUDING, WITHOUT LIMITATION, THE IMPLIED WARRANTY OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE, NON-INFRINGEMENT AND DATA ACCURACY. NIST NEITHER REPRESENTS NOR WARRANTS THAT THE OPERATION OF THE SOFTWARE WILL BE UNINTERRUPTED OR ERROR-FREE, OR THAT ANY DEFECTS WILL BE CORRECTED. NIST DOES NOT WARRANT OR MAKE ANY REPRESENTATIONS REGARDING THE USE OF THE SOFTWARE OR THE RESULTS THEREOF, INCLUDING BUT NOT LIMITED TO THE CORRECTNESS, ACCURACY, RELIABILITY, OR USEFULNESS OF THE SOFTWARE.

# You are solely responsible for determining the appropriateness of using and distributing the software and you assume all risks associated with its use, including but not limited to the risks and costs of program errors, compliance with applicable laws, damage to or loss of data, programs or equipment, and the unavailability or interruption of operation. This software is not intended to be used in any situation where a failure could cause risk of injury or damage to property. The software developed by NIST employees is not subject to copyright protection within the United States.

import torch
import torch.nn as nn
import torch.nn.functional as F

class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.fc1 = nn.Linear(in_channels, out_channels)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.swish = nn.SiLU()
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(out_channels, out_channels)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout_percentage = 0.5
        self.dropout = nn.Dropout(p=self.dropout_percentage)

        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Linear(in_channels, out_channels),
                nn.BatchNorm1d(out_channels)
            )
        self.attention = ChannelAttention(out_channels, out_channels)

    def forward(self, x):
        out = self.fc1(x)
        out2 = self.fc1(x)
        out = self.bn1(out)
        out = self.swish(out)
        out = self.fc2(out)

        out2 = out + self.fc1(x)
        out = self.bn2(out2)
        out = self.swish(out)
        return out

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, out_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels)
        )
        self.fc2 = nn.Sequential(
            nn.Linear(in_channels, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.Linear(in_channels, in_channels // reduction_ratio, bias=False),
            nn.ReLU(),
            nn.Linear(in_channels // reduction_ratio, in_channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x, t):
        x = self.fc(x)
        t = self.fc(t)
        psi = self.relu(x+t)
        psi = self.fc(psi)
        psi = self.sigmoid(psi)
        return x * psi

class ResNet18(nn.Module):
    def __init__(self, num_classes=1):
        super(ResNet18, self).__init__()
        self.in_channels = 16
        self.lin1 = nn.Linear(2, 16)
        self.bn1 = nn.BatchNorm1d(16)
        self.lin2 = nn.Linear(48, 32)
        self.relu = nn.ReLU(inplace=True)
        self.swish = nn.SiLU()

        self.lin3 = nn.Linear(80, 48)
        self.lin4 = nn.Linear(112, 64)
        self.lin5 = nn.Linear(144, 80)
        self.lin6 = nn.Linear(176, 96)
        self.lin7 = nn.Linear(208, 112)
        self.lin8 = nn.Linear(240, 128)

        self.layer1 = self._make_layer(BasicBlock, 16, 1, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 32, 1, stride=1)
        self.layer3 = self._make_layer(BasicBlock, 48, 1, stride=1)
        self.layer4 = self._make_layer(BasicBlock, 64, 1, stride=1)
        self.layer5 = self._make_layer(BasicBlock, 80, 1, stride=1)
        self.layer6 = self._make_layer(BasicBlock, 96, 1, stride=1)
        self.layer7 = self._make_layer(BasicBlock, 112, 1, stride=1)
        self.layer8 = self._make_layer(BasicBlock, 128, 1, stride=1)
        self.layer9 = self._make_layer(BasicBlock, 144, 1, stride=1)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(144, num_classes)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.lin1(x)
        out = self.bn1(out)
        out = self.swish(out)

        out1 = self.layer1(out)
        out2 = self.layer2(out)

        out12 = torch.cat((out1,out2), dim=1)
        out12 = self.lin2(out12)
        out3 = self.layer3(out12)

        out123 = torch.cat((out12,out3), dim=1)
        out123 = self.lin3(out123)
        out4 = self.layer4(out123)

        out1234 = torch.cat((out123,out4), dim=1)
        out1234 = self.lin4(out1234)
        out5 = self.layer5(out1234)

        out12345 = torch.cat((out1234,out5), dim=1)
        out12345 = self.lin5(out12345)
        out6 = self.layer6(out12345)

        out123456 = torch.cat((out12345,out6), dim=1)
        out123456 = self.lin6(out123456)
        out7 = self.layer7(out123456)

        out1234567 = torch.cat((out123456,out7), dim=1)
        out1234567 = self.lin7(out1234567)
        out8 = self.layer8(out1234567)

        out12345678 = torch.cat((out1234567,out8), dim=1)
        out12345678 = self.lin8(out12345678)
        out9 = self.layer9(out12345678)
        out9 = out9.view(out.size(0), -1)
        out = self.fc(out9)
        return out

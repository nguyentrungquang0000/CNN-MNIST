import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    def __init__(self, num_classes=13):
        super().__init__()

     # vì nếu như cứ viết đi viết lại 5 lần thì sẽ rất mất thời gian nên ta sẽ định nghĩa 1 hàm 
        self.conv1 = self.make_block(in_channels=1, out_channels=4)
        self.conv2 = self.make_block(in_channels=4, out_channels=8)
        self.conv3 = self.make_block(in_channels=8, out_channels=16)
        self.conv4 = self.make_block(in_channels=16, out_channels=32)
        self.conv5 = self.make_block(in_channels=32, out_channels=64)
        # self.flatten_features = nn.Flatten()

        self.fc1 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features = 3136, out_features = 256),
            nn.LeakyReLU()
        )
        self.fc2 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features = 256, out_features = 512),
            nn.LeakyReLU()
        )
        self.fc3 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features = 512, out_features = num_classes),
            nn.LeakyReLU()
        )

    def make_block(self, in_channels, out_channels):
        return nn.Sequential(
        #block 1
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding="same"),
        nn.BatchNorm2d(num_features = out_channels),
        nn.LeakyReLU(),
        # block 2
        nn.Conv2d(in_channels=out_channels, out_channels=out_channels, kernel_size=3, stride=1, padding="same"),
        nn.BatchNorm2d(num_features = out_channels),
        nn.LeakyReLU(),
        # thường cứ sau 2 blook sẽ là 1 maxpooling 
        nn.MaxPool2d(kernel_size = 2, stride=2)
    )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        # x = self.flatten_features(x)
        # sau khi ra được hình dạng nhỏ, ta làm phẳng bằng flatten hoặc view 
        # x = x.view(x.shape[0], x.shape[1] * x.shape[2] * x.shape[3])
        x = x.view(x.shape[0], -1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x


if __name__ == "__main__":
#   model = SimpleNeuralNetwork()
    model = SimpleCNN()
    input_data = torch.rand(8,1,224,224)  
    result = model(input_data)
    print(result.shape)




































from typing import Any

from torch import nn


class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.res_block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, kernel_size=3),
            nn.InstanceNorm2d(256),
            nn.ReLU(),
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, kernel_size=3, stride=1),
            nn.InstanceNorm2d(256)
        )

    def forward(self, x):
        return x + self.res_block(x)


class Generator(nn.Module):
    def __init__(self, input_size=128):
        super().__init__()
        self.input_size = input_size
        self.in_seq = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, 64, kernel_size=(7, 7), stride=1),
            nn.InstanceNorm2d(64),
            nn.ReLU()
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU()
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.ReLU()
        )

        num_blocks = 6 if input_size == 128 else 9
        self.res_blocks = nn.Sequential(*[ResBlock() for _ in range(num_blocks)])

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(256, 128,
                               kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(128),
            nn.ReLU()
        )


        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64,
                               kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(64),
            nn.ReLU()
        )

        self.out_seq = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, kernel_size=7, stride=1),
            nn.Tanh()
        )

    def forward(self, x):
        x = self.in_seq(x)
        x = self.down1(x)
        x = self.down2(x)

        x = self.res_blocks(x)

        x = self.up1(x)
        x = self.up2(x)
        y = self.out_seq(x)
        return y


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2),

            nn.Conv2d(512, 1, kernel_size=4, stride=2, padding=1)
        )

    def forward(self, x):
        return self.net(x)





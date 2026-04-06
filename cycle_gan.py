import torch
import torch.nn as nn
import itertools
import os
import glob
import random
import torchvision.utils as vutils
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image

class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super(ResidualBlock, self).__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, kernel_size=3),
            nn.InstanceNorm2d(in_features)
        )

    def forward(self, x):
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    def __init__(self, input_channels=3, output_channels=3, num_residual_blocks=9):
        super(ResNetGenerator, self).__init__()

        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, kernel_size=7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ]

        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features * 2

        for _ in range(num_residual_blocks):
            model += [ResidualBlock(in_features)]

        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_features, out_features, kernel_size=3, stride=1, padding=0),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features // 2

        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_channels, kernel_size=7),
            nn.Tanh()
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class PatchGANDiscriminator(nn.Module):
    def __init__(self, input_channels=3):
        super(PatchGANDiscriminator, self).__init__()

        model = [
            nn.Conv2d(input_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]

        model += [
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True)
        ]

        model += [nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class ImageDataset(Dataset):
    def __init__(self, root_A, root_B, transform=None):
        self.files_A = sorted(glob.glob(os.path.join(root_A, '*.*')))
        self.files_B = sorted(glob.glob(os.path.join(root_B, '*.*')))
        self.transform = transform

    def __getitem__(self, index):
        item_A = self.transform(Image.open(self.files_A[index % len(self.files_A)]).convert('RGB'))
        item_B = self.transform(Image.open(self.files_B[random.randint(0, len(self.files_B) - 1)]).convert('RGB'))
        return item_A, item_B

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    batch_size = 1
    channels = 3
    img_size = 256
    num_epochs = 3
    lr = 0.0002
    beta1 = 0.5
    beta2 = 0.999
    lambda_cycle = 10.0
    lambda_identity = 5.0

    out_dir = 'primary_results'
    os.makedirs(out_dir, exist_ok=True)

    G_AB = ResNetGenerator().to(device)
    G_BA = ResNetGenerator().to(device)
    D_A = PatchGANDiscriminator().to(device)
    D_B = PatchGANDiscriminator().to(device)

    print(f"Generator Params: {count_parameters(G_AB) * 2:,}")
    print(f"Discriminator Params: {count_parameters(D_A) * 2:,}")

    criterion_GAN = nn.MSELoss().to(device)
    criterion_cycle = nn.L1Loss().to(device)
    criterion_identity = nn.L1Loss().to(device)

    optimizer_G = torch.optim.Adam(itertools.chain(G_AB.parameters(), G_BA.parameters()), lr=lr, betas=(beta1, beta2))
    optimizer_D_A = torch.optim.Adam(D_A.parameters(), lr=lr, betas=(beta1, beta2))
    optimizer_D_B = torch.optim.Adam(D_B.parameters(), lr=lr, betas=(beta1, beta2))

    # Improved preprocessing to prevent blur/pixelation
    transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.12), Image.Resampling.LANCZOS), # upscale slightly with high quality
        transforms.RandomCrop((img_size, img_size)),                       # random crop back to size
        transforms.RandomHorizontalFlip(),                                 # data augmentation
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    dataset = ImageDataset(root_A=os.path.join('final_dataset', 'trainA'),
                           root_B=os.path.join('final_dataset', 'trainB'),
                           transform=transform)
                           
    if len(dataset) == 0:
        print("Dataset is empty. Check your image folders.")
        return

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    test_tensor = torch.randn(batch_size, channels, img_size, img_size).to(device)
    patch_shape = D_A(test_tensor).shape
    valid_label = torch.ones(patch_shape, requires_grad=False).to(device)
    fake_label = torch.zeros(patch_shape, requires_grad=False).to(device)

    print("Starting real training loop...")

    for epoch in range(num_epochs):
        for i, (real_A, real_B) in enumerate(dataloader):
            real_A, real_B = real_A.to(device), real_B.to(device)

            # Train G
            G_AB.train()
            G_BA.train()
            optimizer_G.zero_grad()

            loss_id_A = criterion_identity(G_BA(real_A), real_A) * lambda_identity
            loss_id_B = criterion_identity(G_AB(real_B), real_B) * lambda_identity

            fake_B = G_AB(real_A)
            loss_GAN_AB = criterion_GAN(D_B(fake_B), valid_label)

            fake_A = G_BA(real_B)
            loss_GAN_BA = criterion_GAN(D_A(fake_A), valid_label)

            rec_A = G_BA(fake_B)
            loss_cycle_A = criterion_cycle(rec_A, real_A) * lambda_cycle

            rec_B = G_AB(fake_A)
            loss_cycle_B = criterion_cycle(rec_B, real_B) * lambda_cycle

            loss_G = loss_GAN_AB + loss_GAN_BA + loss_cycle_A + loss_cycle_B + loss_id_A + loss_id_B
            loss_G.backward()
            optimizer_G.step()

            # Train D
            optimizer_D_A.zero_grad()
            loss_D_A_real = criterion_GAN(D_A(real_A), valid_label)
            loss_D_A_fake = criterion_GAN(D_A(fake_A.detach()), fake_label)
            loss_D_A = (loss_D_A_real + loss_D_A_fake) * 0.5
            loss_D_A.backward()
            optimizer_D_A.step()

            optimizer_D_B.zero_grad()
            loss_D_B_real = criterion_GAN(D_B(real_B), valid_label)
            loss_D_B_fake = criterion_GAN(D_B(fake_B.detach()), fake_label)
            loss_D_B = (loss_D_B_real + loss_D_B_fake) * 0.5
            loss_D_B.backward()
            optimizer_D_B.step()
            
            # Fast logging
            if i % 100 == 0:
                print(f"[Epoch {epoch+1}/{num_epochs}] [Batch {i}/{len(dataloader)}] "
                      f"G Loss: {loss_G.item():.4f} | D Loss: {((loss_D_A + loss_D_B)/2).item():.4f}")

        # Save view
        with torch.no_grad():
            G_AB.eval()
            G_BA.eval()
            fake_B = G_AB(real_A)
            rec_A = G_BA(fake_B)
            
            save_img_tensor = torch.cat((real_A, fake_B, rec_A), -1) 
            # Scale from [-1, 1] to [0, 1] and clamp to prevent overflow color banding
            save_img_tensor = torch.clamp((save_img_tensor + 1.0) / 2.0, 0.0, 1.0)
            
            save_path = os.path.join(out_dir, f"epoch_{epoch+1}_sample.png")
            vutils.save_image(save_img_tensor.cpu().detach(), save_path, normalize=False)
            print(f"Saved: {save_path}\n")

if __name__ == '__main__':
    main()

import torch
import torch.nn as nn
import itertools
import os
import csv
import glob
import random
import time
import torchvision.utils as vutils
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image


class ResidualBlock(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_features, in_features, 3),
            nn.InstanceNorm2d(in_features),
        )

    def forward(self, x):
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    def __init__(self, input_channels=3, output_channels=3, num_residual_blocks=9):
        super().__init__()

        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        ]

        in_f = 64
        for _ in range(2):
            out_f = in_f * 2
            model += [
                nn.Conv2d(in_f, out_f, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        for _ in range(num_residual_blocks):
            model += [ResidualBlock(in_f)]

        for _ in range(2):
            out_f = in_f // 2
            model += [
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                nn.ReflectionPad2d(1),
                nn.Conv2d(in_f, out_f, 3),
                nn.InstanceNorm2d(out_f),
                nn.ReLU(inplace=True),
            ]
            in_f = out_f

        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_channels, 7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


class PatchGANDiscriminator(nn.Module):
    def __init__(self, input_channels=3):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(input_channels, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 512, 4, stride=1, padding=1),
            nn.InstanceNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(512, 1, 4, stride=1, padding=1),
        )

    def forward(self, x):
        return self.model(x)


class ReplayBuffer:
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.data = []

    def push_and_pop(self, data):
        result = []
        for element in data:
            element = element.unsqueeze(0)
            if len(self.data) < self.max_size:
                self.data.append(element)
                result.append(element)
            else:
                if random.random() > 0.5:
                    idx = random.randint(0, self.max_size - 1)
                    result.append(self.data[idx].clone())
                    self.data[idx] = element
                else:
                    result.append(element)
        return torch.cat(result, dim=0)


class ImageDataset(Dataset):
    def __init__(self, root_A, root_B, transform=None):
        self.files_A = sorted(glob.glob(os.path.join(root_A, '*.*')))
        self.files_B = sorted(glob.glob(os.path.join(root_B, '*.*')))
        self.transform = transform

    def __getitem__(self, index):
        if len(self.files_A) == 0 or len(self.files_B) == 0:
            raise RuntimeError("One of the dataset folders is empty.")
        img_A = Image.open(self.files_A[index % len(self.files_A)]).convert('RGB')
        img_B = Image.open(self.files_B[random.randint(0, len(self.files_B) - 1)]).convert('RGB')
        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)
        return img_A, img_B

    def __len__(self):
        return max(len(self.files_A), len(self.files_B))


class LinearDecayLR:
    def __init__(self, num_epochs, decay_start_epoch):
        self.num_epochs = num_epochs
        self.decay_start_epoch = decay_start_epoch

    def __call__(self, epoch):
        return max(0.0, 1.0 - max(0, epoch - self.decay_start_epoch)
                   / (self.num_epochs - self.decay_start_epoch))


def init_weights(net, gain=0.02):
    def init_func(m):
        class_name = m.__class__.__name__
        if hasattr(m, 'weight') and ('Conv' in class_name):
            nn.init.normal_(m.weight.data, 0.0, gain)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
        elif 'InstanceNorm2d' in class_name and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, gain)
            nn.init.constant_(m.bias.data, 0.0)
    net.apply(init_func)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_qualitative_samples(G_AB, G_BA, sample_images_dir, transform, device, save_path, max_samples=4):
    G_AB.eval()
    G_BA.eval()
    image_files = sorted(glob.glob(os.path.join(sample_images_dir, '*.*')))[:max_samples]
    if not image_files:
        G_AB.train()
        G_BA.train()
        return
    rows = []
    with torch.no_grad():
        for img_path in image_files:
            img = Image.open(img_path).convert('RGB')
            real_A = transform(img).unsqueeze(0).to(device)
            fake_B = G_AB(real_A)
            rec_A  = G_BA(fake_B)
            row = torch.cat([real_A, fake_B, rec_A], dim=-1)
            rows.append(row)
    if rows:
        grid = torch.cat(rows, dim=-2)
        grid = torch.clamp((grid + 1.0) / 2.0, 0.0, 1.0)
        vutils.save_image(grid.cpu(), save_path, normalize=False)
    G_AB.train()
    G_BA.train()


def main():
    NUM_EPOCHS         = 200
    DECAY_START_EPOCH  = 100
    LR                 = 0.0002
    BETA1, BETA2       = 0.5, 0.999
    LAMBDA_CYCLE       = 10.0
    LAMBDA_IDENTITY    = 5.0
    BATCH_SIZE         = 1
    ACCUM_STEPS        = 4
    IMG_SIZE           = 256
    SAMPLE_INTERVAL    = 5
    NUM_WORKERS        = 4

    OUT_DIR     = 'final_results'
    SAMPLE_DIR  = os.path.join(OUT_DIR, 'samples')
    CKPT_DIR    = os.path.join(OUT_DIR, 'checkpoints')
    os.makedirs(SAMPLE_DIR, exist_ok=True)
    os.makedirs(CKPT_DIR, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")
    if device.type == 'cuda':
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU    : {gpu_name}")
        print(f"VRAM   : {vram_gb:.1f} GB")

    G_AB = ResNetGenerator(num_residual_blocks=9).to(device)
    G_BA = ResNetGenerator(num_residual_blocks=9).to(device)
    D_A  = PatchGANDiscriminator().to(device)
    D_B  = PatchGANDiscriminator().to(device)

    init_weights(G_AB)
    init_weights(G_BA)
    init_weights(D_A)
    init_weights(D_B)

    print(f"Generator params (x2): {count_parameters(G_AB) * 2:,}")
    print(f"Discriminator params (x2): {count_parameters(D_A) * 2:,}")

    criterion_GAN      = nn.MSELoss().to(device)
    criterion_cycle    = nn.L1Loss().to(device)
    criterion_identity = nn.L1Loss().to(device)

    optimizer_G   = torch.optim.Adam(
        itertools.chain(G_AB.parameters(), G_BA.parameters()),
        lr=LR, betas=(BETA1, BETA2)
    )
    optimizer_D_A = torch.optim.Adam(D_A.parameters(), lr=LR, betas=(BETA1, BETA2))
    optimizer_D_B = torch.optim.Adam(D_B.parameters(), lr=LR, betas=(BETA1, BETA2))

    lr_lambda = LinearDecayLR(NUM_EPOCHS, DECAY_START_EPOCH)
    scheduler_G   = torch.optim.lr_scheduler.LambdaLR(optimizer_G,   lr_lambda=lr_lambda)
    scheduler_D_A = torch.optim.lr_scheduler.LambdaLR(optimizer_D_A, lr_lambda=lr_lambda)
    scheduler_D_B = torch.optim.lr_scheduler.LambdaLR(optimizer_D_B, lr_lambda=lr_lambda)

    scaler_G   = torch.amp.GradScaler('cuda')
    scaler_D_A = torch.amp.GradScaler('cuda')
    scaler_D_B = torch.amp.GradScaler('cuda')

    fake_A_buffer = ReplayBuffer(max_size=50)
    fake_B_buffer = ReplayBuffer(max_size=50)

    train_transform = transforms.Compose([
        transforms.Resize(int(IMG_SIZE * 1.12), Image.Resampling.LANCZOS),
        transforms.RandomCrop((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE), Image.Resampling.LANCZOS),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    train_dataset = ImageDataset(
        root_A=os.path.join('final_dataset', 'trainA'),
        root_B=os.path.join('final_dataset', 'trainB'),
        transform=train_transform,
    )
    sample_images_dir = os.path.join('final_dataset', 'trainA')

    if len(train_dataset) == 0:
        print("Training dataset is empty. Check final_dataset/trainA and trainB.")
        return

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
    )

    with torch.no_grad():
        dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
        patch_shape = D_A(dummy).shape

    csv_path = os.path.join(OUT_DIR, 'training_log.csv')
    csv_fields = [
        'epoch', 'lr',
        'G_GAN_AB', 'G_GAN_BA', 'G_Cycle_A', 'G_Cycle_B',
        'G_Identity_A', 'G_Identity_B', 'G_Total',
        'D_A', 'D_B', 'epoch_time_sec',
    ]
    with open(csv_path, 'w', newline='') as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    print(f"\nStarting training: {NUM_EPOCHS} epochs, "
          f"gradient accumulation {ACCUM_STEPS} steps (effective batch={BATCH_SIZE * ACCUM_STEPS})")
    print(f"AMP enabled, LR decay starts at epoch {DECAY_START_EPOCH + 1}\n")

    total_batches = len(train_loader)

    for epoch in range(NUM_EPOCHS):
        epoch_start = time.time()

        running = {k: 0.0 for k in [
            'G_GAN_AB', 'G_GAN_BA', 'G_Cycle_A', 'G_Cycle_B',
            'G_Id_A', 'G_Id_B', 'G_Total', 'D_A', 'D_B',
        ]}

        G_AB.train(); G_BA.train()
        D_A.train();  D_B.train()

        valid = torch.ones(patch_shape, device=device)
        fake  = torch.zeros(patch_shape, device=device)

        for i, (real_A, real_B) in enumerate(train_loader):
            real_A = real_A.to(device, non_blocking=True)
            real_B = real_B.to(device, non_blocking=True)

            with torch.amp.autocast('cuda'):
                loss_id_A = criterion_identity(G_BA(real_A), real_A) * LAMBDA_IDENTITY
                loss_id_B = criterion_identity(G_AB(real_B), real_B) * LAMBDA_IDENTITY

                fake_B = G_AB(real_A)
                loss_GAN_AB = criterion_GAN(D_B(fake_B), valid)

                fake_A = G_BA(real_B)
                loss_GAN_BA = criterion_GAN(D_A(fake_A), valid)

                rec_A  = G_BA(fake_B)
                loss_cycle_A = criterion_cycle(rec_A, real_A) * LAMBDA_CYCLE

                rec_B  = G_AB(fake_A)
                loss_cycle_B = criterion_cycle(rec_B, real_B) * LAMBDA_CYCLE

                loss_G = (loss_GAN_AB + loss_GAN_BA
                          + loss_cycle_A + loss_cycle_B
                          + loss_id_A + loss_id_B) / ACCUM_STEPS

            scaler_G.scale(loss_G).backward()

            if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == total_batches:
                scaler_G.step(optimizer_G)
                scaler_G.update()
                optimizer_G.zero_grad()

            with torch.amp.autocast('cuda'):
                fake_A_buf = fake_A_buffer.push_and_pop(fake_A.detach())
                loss_D_A_real = criterion_GAN(D_A(real_A), valid)
                loss_D_A_fake = criterion_GAN(D_A(fake_A_buf), fake)
                loss_D_A_val  = (loss_D_A_real + loss_D_A_fake) * 0.5 / ACCUM_STEPS

            scaler_D_A.scale(loss_D_A_val).backward()

            if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == total_batches:
                scaler_D_A.step(optimizer_D_A)
                scaler_D_A.update()
                optimizer_D_A.zero_grad()

            with torch.amp.autocast('cuda'):
                fake_B_buf = fake_B_buffer.push_and_pop(fake_B.detach())
                loss_D_B_real = criterion_GAN(D_B(real_B), valid)
                loss_D_B_fake = criterion_GAN(D_B(fake_B_buf), fake)
                loss_D_B_val  = (loss_D_B_real + loss_D_B_fake) * 0.5 / ACCUM_STEPS

            scaler_D_B.scale(loss_D_B_val).backward()

            if (i + 1) % ACCUM_STEPS == 0 or (i + 1) == total_batches:
                scaler_D_B.step(optimizer_D_B)
                scaler_D_B.update()
                optimizer_D_B.zero_grad()

            running['G_GAN_AB']  += loss_GAN_AB.item()
            running['G_GAN_BA']  += loss_GAN_BA.item()
            running['G_Cycle_A'] += loss_cycle_A.item()
            running['G_Cycle_B'] += loss_cycle_B.item()
            running['G_Id_A']    += loss_id_A.item()
            running['G_Id_B']    += loss_id_B.item()
            running['G_Total']   += (loss_G.item() * ACCUM_STEPS)
            running['D_A']       += (loss_D_A_val.item() * ACCUM_STEPS)
            running['D_B']       += (loss_D_B_val.item() * ACCUM_STEPS)

            if i % 50 == 0:
                print(f"  [Epoch {epoch+1:>3d}/{NUM_EPOCHS}] "
                      f"[Batch {i:>4d}/{total_batches}] "
                      f"G: {loss_G.item() * ACCUM_STEPS:.4f}  "
                      f"D: {(loss_D_A_val.item() + loss_D_B_val.item()) * ACCUM_STEPS:.4f}")

        scheduler_G.step()
        scheduler_D_A.step()
        scheduler_D_B.step()
        current_lr = optimizer_G.param_groups[0]['lr']

        epoch_time = time.time() - epoch_start
        n = total_batches

        log_row = {
            'epoch':        epoch + 1,
            'lr':           f"{current_lr:.6f}",
            'G_GAN_AB':     f"{running['G_GAN_AB'] / n:.4f}",
            'G_GAN_BA':     f"{running['G_GAN_BA'] / n:.4f}",
            'G_Cycle_A':    f"{running['G_Cycle_A'] / n:.4f}",
            'G_Cycle_B':    f"{running['G_Cycle_B'] / n:.4f}",
            'G_Identity_A': f"{running['G_Id_A'] / n:.4f}",
            'G_Identity_B': f"{running['G_Id_B'] / n:.4f}",
            'G_Total':      f"{running['G_Total'] / n:.4f}",
            'D_A':          f"{running['D_A'] / n:.4f}",
            'D_B':          f"{running['D_B'] / n:.4f}",
            'epoch_time_sec': f"{epoch_time:.1f}",
        }
        with open(csv_path, 'a', newline='') as f:
            csv.DictWriter(f, fieldnames=csv_fields).writerow(log_row)

        print(f"\n{'='*60}")
        print(f"  Epoch {epoch+1:>3d}/{NUM_EPOCHS}  |  "
              f"lr={current_lr:.6f}  |  time={epoch_time:.1f}s")
        print(f"  G_Total={running['G_Total']/n:.4f}  "
              f"D_A={running['D_A']/n:.4f}  "
              f"D_B={running['D_B']/n:.4f}")
        print(f"{'='*60}\n")

        if (epoch + 1) % SAMPLE_INTERVAL == 0:
            sample_path = os.path.join(SAMPLE_DIR, f"epoch_{epoch+1:03d}.png")
            save_qualitative_samples(G_AB, G_BA, sample_images_dir, test_transform, device, sample_path)
            print(f"  Sample saved: {sample_path}")

        if (epoch + 1) % 25 == 0 or (epoch + 1) == NUM_EPOCHS:
            ckpt = {
                'epoch': epoch + 1,
                'G_AB': G_AB.state_dict(),
                'G_BA': G_BA.state_dict(),
                'D_A':  D_A.state_dict(),
                'D_B':  D_B.state_dict(),
                'optimizer_G':   optimizer_G.state_dict(),
                'optimizer_D_A': optimizer_D_A.state_dict(),
                'optimizer_D_B': optimizer_D_B.state_dict(),
                'scheduler_G':   scheduler_G.state_dict(),
                'scheduler_D_A': scheduler_D_A.state_dict(),
                'scheduler_D_B': scheduler_D_B.state_dict(),
                'scaler_G':   scaler_G.state_dict(),
                'scaler_D_A': scaler_D_A.state_dict(),
                'scaler_D_B': scaler_D_B.state_dict(),
            }
            ckpt_path = os.path.join(CKPT_DIR, f"ckpt_epoch_{epoch+1:03d}.pth")
            torch.save(ckpt, ckpt_path)
            print(f"  Checkpoint saved: {ckpt_path}")

    torch.save(G_AB.state_dict(), os.path.join(OUT_DIR, 'G_AB_final.pth'))
    torch.save(G_BA.state_dict(), os.path.join(OUT_DIR, 'G_BA_final.pth'))
    print(f"\nTraining complete. Models saved to {OUT_DIR}/")
    print(f"Training log: {csv_path}")


if __name__ == '__main__':
    main()

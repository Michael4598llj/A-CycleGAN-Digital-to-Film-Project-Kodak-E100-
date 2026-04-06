import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import os

plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 200
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

OUT_DIR = 'final_results'
PLOT_DIR = os.path.join(OUT_DIR, 'plots')
os.makedirs(PLOT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(OUT_DIR, 'training_log.csv'))

print(f"Loaded {len(df)} epochs of training data")
print(f"Epoch range: {df['epoch'].min()} - {df['epoch'].max()}")
print(f"Final LR: {df['lr'].iloc[-1]}")
print()

# === Plot 1: Generator vs Discriminator Loss ===
fig, ax1 = plt.subplots(figsize=(12, 6))

color_g = '#E74C3C'
color_d = '#3498DB'

ax1.plot(df['epoch'], df['G_Total'], color=color_g, linewidth=1.5, alpha=0.3, label='_nolegend_')
window = 5
g_smooth = df['G_Total'].rolling(window=window, center=True).mean()
d_a_smooth = df['D_A'].rolling(window=window, center=True).mean()
d_b_smooth = df['D_B'].rolling(window=window, center=True).mean()
d_avg = (df['D_A'] + df['D_B']) / 2
d_avg_smooth = d_avg.rolling(window=window, center=True).mean()

ax1.plot(df['epoch'], g_smooth, color=color_g, linewidth=2.5, label='Generator Total Loss')
ax1.set_xlabel('Epoch', fontsize=14)
ax1.set_ylabel('Generator Loss', color=color_g, fontsize=14)
ax1.tick_params(axis='y', labelcolor=color_g)

ax2 = ax1.twinx()
ax2.plot(df['epoch'], d_avg, color=color_d, linewidth=1.5, alpha=0.3, label='_nolegend_')
ax2.plot(df['epoch'], d_avg_smooth, color=color_d, linewidth=2.5, label='Discriminator Avg Loss')
ax2.set_ylabel('Discriminator Loss', color=color_d, fontsize=14)
ax2.tick_params(axis='y', labelcolor=color_d)

ax1.axvline(x=100, color='gray', linestyle='--', alpha=0.7, linewidth=1)
ax1.annotate('LR decay starts', xy=(100, ax1.get_ylim()[1]), fontsize=10,
             ha='center', va='top', color='gray')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=11)

plt.title('CycleGAN Training: Generator vs Discriminator Loss', fontsize=16, fontweight='bold')
plt.tight_layout()
save_path = os.path.join(PLOT_DIR, 'loss_curve_G_vs_D.png')
plt.savefig(save_path, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.close()


# === Plot 2: Generator Loss Components Breakdown ===
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(df['epoch'], df['G_GAN_AB'], alpha=0.4, color='#E74C3C')
axes[0].plot(df['epoch'], df['G_GAN_AB'].rolling(window=window, center=True).mean(),
             linewidth=2.5, color='#E74C3C', label='G_GAN (A→B)')
axes[0].plot(df['epoch'], df['G_GAN_BA'], alpha=0.4, color='#E67E22')
axes[0].plot(df['epoch'], df['G_GAN_BA'].rolling(window=window, center=True).mean(),
             linewidth=2.5, color='#E67E22', label='G_GAN (B→A)')
axes[0].set_title('GAN Loss', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Epoch')
axes[0].legend()

axes[1].plot(df['epoch'], df['G_Cycle_A'], alpha=0.4, color='#2ECC71')
axes[1].plot(df['epoch'], df['G_Cycle_A'].rolling(window=window, center=True).mean(),
             linewidth=2.5, color='#2ECC71', label='Cycle A')
axes[1].plot(df['epoch'], df['G_Cycle_B'], alpha=0.4, color='#1ABC9C')
axes[1].plot(df['epoch'], df['G_Cycle_B'].rolling(window=window, center=True).mean(),
             linewidth=2.5, color='#1ABC9C', label='Cycle B')
axes[1].set_title('Cycle Consistency Loss (×10)', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Epoch')
axes[1].legend()

axes[2].plot(df['epoch'], df['G_Identity_A'], alpha=0.4, color='#9B59B6')
axes[2].plot(df['epoch'], df['G_Identity_A'].rolling(window=window, center=True).mean(),
             linewidth=2.5, color='#9B59B6', label='Identity A')
axes[2].plot(df['epoch'], df['G_Identity_B'], alpha=0.4, color='#8E44AD')
axes[2].plot(df['epoch'], df['G_Identity_B'].rolling(window=window, center=True).mean(),
             linewidth=2.5, color='#8E44AD', label='Identity B')
axes[2].set_title('Identity Loss (×5)', fontsize=14, fontweight='bold')
axes[2].set_xlabel('Epoch')
axes[2].legend()

for ax in axes:
    ax.axvline(x=100, color='gray', linestyle='--', alpha=0.5)

plt.suptitle('Generator Loss Components Breakdown', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
save_path = os.path.join(PLOT_DIR, 'loss_components.png')
plt.savefig(save_path, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.close()


# === Plot 3: D_A vs D_B ===
fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(df['epoch'], df['D_A'], alpha=0.3, color='#3498DB')
ax.plot(df['epoch'], d_a_smooth, linewidth=2.5, color='#3498DB', label='D_A (judges domain A)')
ax.plot(df['epoch'], df['D_B'], alpha=0.3, color='#E74C3C')
ax.plot(df['epoch'], d_b_smooth, linewidth=2.5, color='#E74C3C', label='D_B (judges domain B)')
ax.axvline(x=100, color='gray', linestyle='--', alpha=0.5)
ax.set_xlabel('Epoch', fontsize=14)
ax.set_ylabel('Discriminator Loss', fontsize=14)
ax.set_title('Discriminator Loss: D_A vs D_B', fontsize=16, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
save_path = os.path.join(PLOT_DIR, 'loss_D_A_vs_D_B.png')
plt.savefig(save_path, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.close()


# === Plot 4: Learning Rate Schedule ===
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(df['epoch'], df['lr'], linewidth=2.5, color='#F39C12')
ax.fill_between(df['epoch'], 0, df['lr'], alpha=0.15, color='#F39C12')
ax.set_xlabel('Epoch', fontsize=14)
ax.set_ylabel('Learning Rate', fontsize=14)
ax.set_title('Learning Rate Schedule (Linear Decay after Epoch 100)', fontsize=16, fontweight='bold')
ax.axvline(x=100, color='gray', linestyle='--', alpha=0.5)
plt.tight_layout()
save_path = os.path.join(PLOT_DIR, 'lr_schedule.png')
plt.savefig(save_path, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.close()


# === Plot 5: Epoch Comparison (25, 100, 200) ===
sample_dir = os.path.join(OUT_DIR, 'samples')
epochs_to_show = [25, 100, 200]

fig, axes = plt.subplots(1, 3, figsize=(21, 7))
for idx, ep in enumerate(epochs_to_show):
    img_path = os.path.join(sample_dir, f'epoch_{ep:03d}.png')
    if os.path.exists(img_path):
        img = mpimg.imread(img_path)
        axes[idx].imshow(img)
        g_loss = df[df['epoch'] == ep]['G_Total'].values[0]
        lr_val = df[df['epoch'] == ep]['lr'].values[0]
        axes[idx].set_title(f'Epoch {ep}\nG_Total={g_loss:.4f} | lr={lr_val:.6f}',
                           fontsize=13, fontweight='bold')
    else:
        axes[idx].text(0.5, 0.5, f'Epoch {ep}\nNot Found', transform=axes[idx].transAxes,
                      ha='center', va='center', fontsize=16)
    axes[idx].axis('off')

plt.suptitle('Qualitative Comparison: Digital → Film → Reconstructed\n(Left: Original | Center: Generated Film | Right: Reconstructed)',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
save_path = os.path.join(PLOT_DIR, 'epoch_comparison_25_100_200.png')
plt.savefig(save_path, bbox_inches='tight')
print(f"Saved: {save_path}")
plt.close()


# === Print Summary Statistics ===
print("\n" + "=" * 60)
print("TRAINING SUMMARY")
print("=" * 60)

first = df.iloc[0]
last = df.iloc[-1]
best_g = df.loc[df['G_Total'].idxmin()]

print(f"\n  Epoch 1   → G_Total: {first['G_Total']:.4f}  D_A: {first['D_A']:.4f}  D_B: {first['D_B']:.4f}")
print(f"  Epoch 100 → G_Total: {df[df['epoch']==100]['G_Total'].values[0]:.4f}  (LR decay starts)")
print(f"  Epoch 200 → G_Total: {last['G_Total']:.4f}  D_A: {last['D_A']:.4f}  D_B: {last['D_B']:.4f}")
print(f"\n  Best G_Total: {best_g['G_Total']:.4f} at epoch {int(best_g['epoch'])}")
print(f"  Total training time: {df['epoch_time_sec'].sum() / 3600:.1f} hours")
print(f"  Avg time per epoch:  {df['epoch_time_sec'].mean():.1f} seconds")

print(f"\n  All plots saved to: {PLOT_DIR}/")
print("=" * 60)

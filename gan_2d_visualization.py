"""
GAN Training with 2D Visualization
Trains a GAN to transform random noise into a target 2D distribution
and visualizes the gradual transformation during training.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import torch
import torch.nn as nn
import torch.optim as optim
from IPython.display import HTML

# Set random seeds for reproducibility
np.random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


# ============================================================================
# Target Distribution (Mixture of Gaussians in 2D)
# ============================================================================

def sample_target_distribution(n_samples):
    """Sample from a mixture of Gaussians forming a circle pattern."""
    n_modes = 8
    radius = 2.0
    std = 0.15
    
    # Choose random mode for each sample
    modes = np.random.randint(0, n_modes, size=n_samples)
    angles = 2 * np.pi * modes / n_modes
    
    # Sample from Gaussians centered on circle
    x = radius * np.cos(angles) + np.random.normal(0, std, size=n_samples)
    y = radius * np.sin(angles) + np.random.normal(0, std, size=n_samples)
    
    return np.stack([x, y], axis=1).astype(np.float32)


# ============================================================================
# Generator and Discriminator Networks
# ============================================================================

class Generator(nn.Module):
    def __init__(self, latent_dim=2, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # Output 2D points
        )
    
    def forward(self, z):
        return self.net(z)


class Discriminator(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        return self.net(x)


# ============================================================================
# Training Loop
# ============================================================================

def train_gan(n_iterations=5000, batch_size=512, latent_dim=2, lr=0.0002):
    """Train GAN and collect snapshots for visualization."""
    
    # Initialize networks
    G = Generator(latent_dim=latent_dim).to(device)
    D = Discriminator().to(device)
    
    # Optimizers
    optimizer_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    optimizer_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))
    
    # Loss function
    criterion = nn.BCELoss()
    
    # Storage for visualization
    snapshots = []
    snapshot_intervals = [0, 10, 25, 50, 100, 200, 500, 1000, 2000, 3000, 5000]
    
    # Fixed noise for consistent visualization
    fixed_noise = torch.randn(1000, latent_dim).to(device)
    
    print("Starting GAN training...")
    
    for iteration in range(n_iterations + 1):
        # ================================================================
        # Train Discriminator
        # ================================================================
        D.zero_grad()
        
        # Real samples
        real_samples = sample_target_distribution(batch_size)
        real_samples = torch.tensor(real_samples).to(device)
        real_labels = torch.ones(batch_size, 1).to(device)
        
        # Fake samples
        noise = torch.randn(batch_size, latent_dim).to(device)
        fake_samples = G(noise)
        fake_labels = torch.zeros(batch_size, 1).to(device)
        
        # Discriminator loss
        real_output = D(real_samples)
        fake_output = D(fake_samples.detach())
        
        d_loss_real = criterion(real_output, real_labels)
        d_loss_fake = criterion(fake_output, fake_labels)
        d_loss = d_loss_real + d_loss_fake
        
        d_loss.backward()
        optimizer_D.step()
        
        # ================================================================
        # Train Generator
        # ================================================================
        G.zero_grad()
        
        fake_output = D(fake_samples)
        g_loss = criterion(fake_output, real_labels)  # Try to fool discriminator
        
        g_loss.backward()
        optimizer_G.step()
        
        # ================================================================
        # Save snapshots for visualization
        # ================================================================
        if iteration in snapshot_intervals:
            with torch.no_grad():
                generated = G(fixed_noise).cpu().numpy()
                snapshots.append({
                    'iteration': iteration,
                    'generated': generated.copy(),
                    'd_loss': d_loss.item(),
                    'g_loss': g_loss.item()
                })
            
            if iteration % 100 == 0:
                print(f"Iteration {iteration:5d} | D Loss: {d_loss.item():.4f} | G Loss: {g_loss.item():.4f}")
    
    print("\nTraining complete!")
    return G, D, snapshots


# ============================================================================
# Visualization Functions
# ============================================================================

def plot_snapshots(snapshots, n_real_samples=2000):
    """Plot generator output at different training stages."""
    
    # Sample real distribution once
    real_samples = sample_target_distribution(n_real_samples)
    
    n_snapshots = len(snapshots)
    cols = 4
    rows = (n_snapshots + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten() if n_snapshots > 1 else [axes]
    
    for idx, snapshot in enumerate(snapshots):
        ax = axes[idx]
        
        # Plot real distribution (faint)
        ax.scatter(real_samples[:, 0], real_samples[:, 1], 
                  alpha=0.1, s=5, c='blue', label='Real')
        
        # Plot generated samples
        gen = snapshot['generated']
        ax.scatter(gen[:, 0], gen[:, 1], 
                  alpha=0.6, s=5, c='red', label='Generated')
        
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect('equal')
        ax.set_title(f"Iteration {snapshot['iteration']}\n"
                    f"D Loss: {snapshot['d_loss']:.3f} | G Loss: {snapshot['g_loss']:.3f}")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend()
    
    # Hide unused subplots
    for idx in range(len(snapshots), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.savefig('gan_training_progression.png', dpi=150, bbox_inches='tight')
    print("Saved: gan_training_progression.png")
    plt.show()


def create_animation(snapshots, n_real_samples=2000, interval=500):
    """Create animated visualization of training progression."""
    
    real_samples = sample_target_distribution(n_real_samples)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    def update(frame_idx):
        ax.clear()
        snapshot = snapshots[frame_idx]
        
        # Plot real distribution
        ax.scatter(real_samples[:, 0], real_samples[:, 1], 
                  alpha=0.15, s=10, c='blue', label='Target Distribution')
        
        # Plot generated samples
        gen = snapshot['generated']
        ax.scatter(gen[:, 0], gen[:, 1], 
                  alpha=0.6, s=10, c='red', label='Generated Samples')
        
        ax.set_xlim(-3.5, 3.5)
        ax.set_ylim(-3.5, 3.5)
        ax.set_aspect('equal')
        ax.set_title(f"GAN Training Progress - Iteration {snapshot['iteration']}\n"
                    f"Discriminator Loss: {snapshot['d_loss']:.4f} | "
                    f"Generator Loss: {snapshot['g_loss']:.4f}",
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        ax.set_xlabel('X', fontsize=12)
        ax.set_ylabel('Y', fontsize=12)
    
    anim = FuncAnimation(fig, update, frames=len(snapshots), 
                        interval=interval, repeat=True)
    
    plt.close()
    return anim


def plot_final_comparison(G, n_samples=3000, latent_dim=2):
    """Plot final generator output vs real distribution."""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    # Real distribution
    real_samples = sample_target_distribution(n_samples)
    axes[0].scatter(real_samples[:, 0], real_samples[:, 1], alpha=0.5, s=5, c='blue')
    axes[0].set_title('Target Distribution (Real)', fontsize=14, fontweight='bold')
    axes[0].set_xlim(-3.5, 3.5)
    axes[0].set_ylim(-3.5, 3.5)
    axes[0].set_aspect('equal')
    axes[0].grid(True, alpha=0.3)
    
    # Generated distribution
    with torch.no_grad():
        noise = torch.randn(n_samples, latent_dim).to(device)
        generated = G(noise).cpu().numpy()
    
    axes[1].scatter(generated[:, 0], generated[:, 1], alpha=0.5, s=5, c='red')
    axes[1].set_title('Generated Distribution', fontsize=14, fontweight='bold')
    axes[1].set_xlim(-3.5, 3.5)
    axes[1].set_ylim(-3.5, 3.5)
    axes[1].set_aspect('equal')
    axes[1].grid(True, alpha=0.3)
    
    # Overlay
    axes[2].scatter(real_samples[:, 0], real_samples[:, 1], 
                   alpha=0.3, s=5, c='blue', label='Real')
    axes[2].scatter(generated[:, 0], generated[:, 1], 
                   alpha=0.3, s=5, c='red', label='Generated')
    axes[2].set_title('Overlay Comparison', fontsize=14, fontweight='bold')
    axes[2].set_xlim(-3.5, 3.5)
    axes[2].set_ylim(-3.5, 3.5)
    axes[2].set_aspect('equal')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    
    plt.tight_layout()
    plt.savefig('gan_final_result.png', dpi=150, bbox_inches='tight')
    print("Saved: gan_final_result.png")
    plt.show()


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    # Train the GAN
    G, D, snapshots = train_gan(
        n_iterations=5000,
        batch_size=512,
        latent_dim=2,
        lr=0.0002
    )
    
    print(f"\nCollected {len(snapshots)} snapshots during training")
    
    # Visualize training progression
    print("\nCreating training progression plot...")
    plot_snapshots(snapshots)
    
    # Create animation
    print("\nCreating animation...")
    anim = create_animation(snapshots, interval=500)
    
    # Save animation
    try:
        anim.save('gan_training_animation.gif', writer='pillow', fps=2)
        print("Saved: gan_training_animation.gif")
    except Exception as e:
        print(f"Could not save animation: {e}")
        print("Animation created but not saved (requires pillow or imagemagick)")
    
    # Plot final comparison
    print("\nCreating final comparison plot...")
    plot_final_comparison(G)
    
    print("\n" + "="*60)
    print("GAN Training Complete!")
    print("Generated files:")
    print("  - gan_training_progression.png")
    print("  - gan_final_result.png")
    print("  - gan_training_animation.gif (if pillow installed)")
    print("="*60)

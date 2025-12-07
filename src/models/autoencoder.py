import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# --- Base Components ---

class Encoder(nn.Module):
    def __init__(self, input_channels=3, base_channels=32, embedding_dim=64, layers=4):
        super(Encoder, self).__init__()
        self.layers = nn.ModuleList()
        current_channels = input_channels
        
        # Convolutional layers for downsampling
        for i in range(layers):
            out_channels = base_channels * (2 ** i)
            self.layers.append(
                nn.Sequential(
                    nn.Conv2d(current_channels, out_channels, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.LeakyReLU(0.2, inplace=True)
                )
            )
            current_channels = out_channels
            
        self.flatten = nn.Flatten()
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1)) 
        self.fc = nn.Linear(current_channels, embedding_dim)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        x = self.global_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

class Decoder(nn.Module):
    def __init__(self, embedding_dim=64, base_channels=32, layers=4, output_channels=3):
        super(Decoder, self).__init__()
        self.layers = layers
        self.base_channels = base_channels
        
        # Start from the deepest channel count
        self.initial_channels = base_channels * (2 ** (layers - 1))
        
        self.fc = nn.Linear(embedding_dim, self.initial_channels * 4 * 4) # Start small (4x4)
        
        self.decoder_layers = nn.ModuleList()
        current_channels = self.initial_channels
        
        for i in range(layers):
            out_channels = current_channels // 2 if i < layers - 1 else base_channels
            self.decoder_layers.append(
                nn.Sequential(
                    nn.ConvTranspose2d(current_channels, out_channels, kernel_size=4, stride=2, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True)
                )
            )
            current_channels = out_channels
            
        self.final_layer = nn.Conv2d(base_channels, output_channels, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, self.initial_channels, 4, 4) # 4x4 start
        
        for layer in self.decoder_layers:
            x = layer(x)
            
        x = self.final_layer(x)
        return torch.sigmoid(x)

# --- Models ---

class VanillaAE(nn.Module):
    def __init__(self, config):
        super(VanillaAE, self).__init__()
        self.encoder = Encoder(
            input_channels=config['model']['input_channels'],
            base_channels=config['model']['base_channels'],
            embedding_dim=config['model']['embedding_dim'],
            layers=config['model']['layers']
        )
        self.decoder = Decoder(
            embedding_dim=config['model']['embedding_dim'],
            base_channels=config['model']['base_channels'],
            layers=config['model']['layers'],
            output_channels=config['model']['input_channels']
        )

    def forward(self, x):
        embedding = self.encoder(x)
        reconstruction = self.decoder(embedding)
        return reconstruction, embedding

class VAE(nn.Module):
    def __init__(self, config):
        super(VAE, self).__init__()
        # Encoder backbone (same as AE but without final FC)
        self.encoder_backbone = Encoder(
            input_channels=config['model']['input_channels'],
            base_channels=config['model']['base_channels'],
            embedding_dim=config['model']['embedding_dim'], # Temporary, not used
            layers=config['model']['layers']
        )
        # Remove the final FC from backbone to get features directly
        # Re-implementing parts of Encoder to split mu/logvar would be cleaner, 
        # but for code reuse we can just replace the final FC or add on top.
        # Let's just subclass or modify. 
        # Actually, let's just use the Encoder's feature size.
        
        # Re-instantiate encoder layers manually to access the feature map size
        # Or just assume the same structure.
        # Let's build a custom encoder for VAE that outputs mu and logvar
        
        layers = config['model']['layers']
        base_channels = config['model']['base_channels']
        current_channels = config['model']['input_channels']
        self.enc_layers = nn.ModuleList()
        for i in range(layers):
            out_channels = base_channels * (2 ** i)
            self.enc_layers.append(
                nn.Sequential(
                    nn.Conv2d(current_channels, out_channels, kernel_size=3, stride=2, padding=1),
                    nn.BatchNorm2d(out_channels),
                    nn.LeakyReLU(0.2, inplace=True)
                )
            )
            current_channels = out_channels
            
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        
        embedding_dim = config['model']['embedding_dim']
        self.fc_mu = nn.Linear(current_channels, embedding_dim)
        self.fc_logvar = nn.Linear(current_channels, embedding_dim)
        
        self.decoder = Decoder(
            embedding_dim=embedding_dim,
            base_channels=base_channels,
            layers=layers,
            output_channels=config['model']['input_channels']
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # Encode
        h = x
        for layer in self.enc_layers:
            h = layer(h)
        h = self.global_pool(h)
        h = self.flatten(h)
        
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        z = self.reparameterize(mu, logvar)
        
        reconstruction = self.decoder(z)
        
        # Return recon, z, and KL components
        return reconstruction, z, mu, logvar

class ViTAE(nn.Module):
    def __init__(self, config):
        super(ViTAE, self).__init__()
        image_size = config['data']['image_size'][0]
        patch_size = 8
        dim = config['model']['embedding_dim']
        depth = 4
        heads = 4
        mlp_dim = dim * 2
        channels = config['model']['input_channels']
        
        assert image_size % patch_size == 0, "Image size must be divisible by patch size"
        num_patches = (image_size // patch_size) ** 2
        patch_dim = channels * patch_size ** 2
        
        self.patch_embedding = nn.Linear(patch_dim, dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        
        self.to_latent = nn.Identity()
        
        # Simple Decoder (Conv based for better image reconstruction)
        # Project latent back to spatial feature map
        self.decoder_input = nn.Linear(dim, dim * 4 * 4) # Start 4x4
        self.decoder = Decoder(
            embedding_dim=dim, # We won't use this arg in the same way, but reuse the class
            base_channels=32,
            layers=4, # Upsample 4 times: 4->8->16->32->64 (if 64x64)
            output_channels=channels
        )
        # Override decoder's fc to match
        self.decoder.fc = nn.Linear(dim, 32 * (2**3) * 4 * 4) 

    def forward(self, x):
        # x: (B, C, H, W)
        p = 8 # patch size
        # Patchify
        # (B, C, H, W) -> (B, N, P*P*C)
        B, C, H, W = x.shape
        x_patches = x.unfold(2, p, p).unfold(3, p, p).permute(0, 2, 3, 1, 4, 5).contiguous().view(B, -1, p*p*C)
        
        x_emb = self.patch_embedding(x_patches)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x_emb = torch.cat((cls_tokens, x_emb), dim=1)
        x_emb += self.pos_embedding[:, :x_emb.size(1)]
        
        # Transformer
        x_trans = self.transformer(x_emb)
        
        # Use CLS token as latent
        latent = self.to_latent(x_trans[:, 0])
        
        # Decode
        reconstruction = self.decoder(latent)
        
        return reconstruction, latent

def get_model(config):
    model_type = config['model'].get('type', 'ae').lower()
    if model_type == 'vae':
        return VAE(config)
    elif model_type == 'vit_ae':
        return ViTAE(config)
    elif model_type == 'dae':
        return VanillaAE(config) # DAE uses same arch, noise handled in train
    else:
        return VanillaAE(config)

if __name__ == "__main__":
    # Test
    config = {
        'model': {'type': 'vit_ae', 'input_channels': 3, 'base_channels': 32, 'embedding_dim': 64, 'layers': 4},
        'data': {'image_size': [64, 64]}
    }
    model = get_model(config)
    x = torch.randn(1, 3, 64, 64)
    if isinstance(model, VAE):
        r, z, mu, logvar = model(x)
        print(f"VAE: {r.shape}, {z.shape}")
    else:
        r, z = model(x)
        print(f"AE/ViT: {r.shape}, {z.shape}")

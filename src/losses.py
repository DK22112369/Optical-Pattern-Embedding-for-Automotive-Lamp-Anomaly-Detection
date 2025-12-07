import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class PerceptualLoss(nn.Module):
    def __init__(self, requires_grad=False):
        super(PerceptualLoss, self).__init__()
        # Load VGG16 pretrained on ImageNet
        vgg_pretrained_features = models.vgg16(pretrained=True).features
        
        # Extract layers for feature comparison (e.g., relu1_2, relu2_2, relu3_3)
        # Indices: 3, 8, 15, 22
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        
        for x in range(4):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(4, 9):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(9, 16):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
            
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False
                
    def forward(self, x, y):
        # Normalize inputs if needed, but assuming standard scaling roughly matches
        h_x = x
        h_y = y
        
        h_x1 = self.slice1(h_x)
        h_y1 = self.slice1(h_y)
        
        h_x2 = self.slice2(h_x1)
        h_y2 = self.slice2(h_y1)
        
        h_x3 = self.slice3(h_x2)
        h_y3 = self.slice3(h_y2)
        
        loss = F.mse_loss(h_x1, h_y1) + F.mse_loss(h_x2, h_y2) + F.mse_loss(h_x3, h_y3)
        return loss

class CenterWeightedMSE(nn.Module):
    def __init__(self, image_size=(64, 64), sigma=0.5):
        super(CenterWeightedMSE, self).__init__()
        self.image_size = image_size
        self.sigma = sigma
        self.weight_map = self._create_weight_map()
        
    def _create_weight_map(self):
        H, W = self.image_size
        y = torch.linspace(-1, 1, H)
        x = torch.linspace(-1, 1, W)
        xx, yy = torch.meshgrid(x, y, indexing='xy')
        
        # Gaussian centered at (0,0)
        d = torch.sqrt(xx*xx + yy*yy)
        g = torch.exp(-(d**2 / (2.0 * self.sigma**2)))
        
        # Normalize to have mean 1 so scale is comparable to MSE
        g = g / g.mean()
        
        return g.view(1, 1, H, W) # (1, 1, H, W)
        
    def forward(self, pred, target):
        if self.weight_map.device != pred.device:
            self.weight_map = self.weight_map.to(pred.device)
            
        diff = (pred - target) ** 2
        weighted_diff = diff * self.weight_map
        return weighted_diff.mean()

class CompositeLoss(nn.Module):
    def __init__(self, config):
        super(CompositeLoss, self).__init__()
        self.losses = []
        loss_names = config['train']['loss'].split('+')
        
        self.use_mse = 'mse' in loss_names
        self.use_center = 'center_mse' in loss_names
        self.use_perceptual = 'perceptual' in loss_names
        
        if self.use_center:
            self.center_loss = CenterWeightedMSE(image_size=tuple(config['data']['image_size']))
        else:
            self.mse = nn.MSELoss()
            
        if self.use_perceptual:
            self.perceptual = PerceptualLoss()
            self.perceptual_weight = 0.1 # Weight for perceptual loss
            
    def forward(self, pred, target):
        total_loss = 0.0
        
        if self.use_center:
            total_loss += self.center_loss(pred, target)
        elif self.use_mse:
            total_loss += F.mse_loss(pred, target)
            
        if self.use_perceptual:
            total_loss += self.perceptual_weight * self.perceptual(pred, target)
            
        return total_loss

def get_loss_function(config):
    return CompositeLoss(config)

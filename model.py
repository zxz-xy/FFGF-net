import torch.nn as nn
import torch
import torch.nn.functional as F
import math
from pathlib import Path
import timm

from CAS import AdditiveTokenMixer
from ELA import ELA
from patch_attention import PatchAttentionBlock

from CanopyTextureAnalyzer import CanopyTextureAnalyzer


class BAP1D(nn.Module):
    def __init__(self, feature_size, max_samples, num_parts, output_dim):
        super(BAP1D, self).__init__()
        self.feature_size = feature_size
        self.max_samples = max_samples
        self.output_dim = output_dim
        self.num_parts = num_parts

        self.W = nn.Parameter(torch.randn(feature_size, num_parts) * (1 / math.sqrt(feature_size)))
        self.b = nn.Parameter(torch.randn(num_parts) * (1 / math.sqrt(feature_size)))
        self.fc = nn.Parameter(torch.randn(num_parts * feature_size, output_dim) * (1 / math.sqrt(num_parts)))

    def forward(self, reshaped_input):
        attention = reshaped_input @ self.W + self.b
        attention = F.softmax(attention, dim=-1)
        attention = attention.view(-1, self.max_samples, self.num_parts)
        attention = attention.transpose(1, 2)

        reshaped_input = reshaped_input.view(-1, self.max_samples, self.feature_size)
        bap_feature_matrix = torch.bmm(attention, reshaped_input)
        bap_feature_matrix = bap_feature_matrix.transpose(1, 2)

        bap_feature_matrix = F.normalize(bap_feature_matrix, p=2, dim=1)
        feature_matrix = bap_feature_matrix.contiguous().view(-1, self.num_parts * self.feature_size)
        bap_feature_matrix = feature_matrix @ self.fc

        return bap_feature_matrix, feature_matrix


class GLUReduction(nn.Module):
    def __init__(self, in_channels=2048, out_channels=1024):
        super().__init__()
        self.out_channels = out_channels
        self.proj = nn.Conv2d(in_channels, out_channels * 2, kernel_size=1)
        self.glu = nn.GLU(dim=-2)

    def forward(self, x):
        x_proj = self.proj(x)
        return self.glu(x_proj.view(*x_proj.shape[:2], -1)).view(-1, self.out_channels, *x_proj.shape[2:])


class ReduceChannelBN(nn.Module):
    def __init__(self, channels, reduction_ratio=8):
        super(ReduceChannelBN, self).__init__()
        out_channels = max(1, channels // reduction_ratio)
        self.glu = GLUReduction(channels, out_channels)
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout2d(0.5)
        self.out_channels = out_channels

    def forward(self, x):
        return self.dropout(self.bn(self.glu(x)))


class FFGFLayers(nn.Module):
    def __init__(self, channels, pool_size, num_parts, out_dim, resolution=42):
        super(FFGFLayers, self).__init__()
        self.num_rois = 9
        self.rcb = ReduceChannelBN(channels)
        channels = 256
        self.channels = channels
        self.pool_size = pool_size
        self.resolution = resolution

        self.ela = ELA(channels, 'B')
        self.atm = AdditiveTokenMixer(channels, True)
        self.texture_analyzer_post = CanopyTextureAnalyzer(channels)
        self.texture_analyzer_pre = CanopyTextureAnalyzer(channels)

        self.patch_extractor = CanopyPatchExtractor(pool_size=pool_size, resolution=resolution, kernel_size=22, num_rois=self.num_rois)
        self.patch_attention = PatchAttentionBlock(channels=channels, pool_size=pool_size, num_rois=self.num_rois)
        self.bap = BAP1D(feature_size=channels, max_samples=self.num_rois + 1, num_parts=num_parts, output_dim=out_dim)
        self.batch_norm = nn.BatchNorm1d(out_dim)

        self.use_pre_texture = True
        self.use_post_texture = False

    def forward(self, x):
        num_batch = x.shape[0]
        x = self.rcb(x)

        if self.use_pre_texture:
            x = self.texture_analyzer_pre(x)

        x = self.atm(x)
        x_final = self.ela(x)

        if self.use_post_texture:
            x_final = self.texture_analyzer_post(x_final)

        x_resized = F.interpolate(x_final, size=(self.resolution, self.resolution), mode='bilinear',
                                  align_corners=False)

        patches = self.patch_extractor(x_resized)

        patches = torch.concat([patches, x_final.unsqueeze(1)], dim=1).view(num_batch, self.num_rois + 1, -1)
        patch_att_output = self.patch_attention(patches)

        logits, feature_matrix = self.bap(patch_att_output)
        y = self.batch_norm(logits)
        return y, feature_matrix

    def set_texture_usage(self, use):
        self.use_texture_features = use


class FFGF(nn.Module):
    def __init__(self, channels, pool_size, num_parts, out_dim, resolution=42):
        super(FFGF, self).__init__()
        feature_extractor = timm.create_model('xception', pretrained=True, num_classes=0)
        self.feature_extractor = torch.nn.Sequential(*(list(feature_extractor.children())[:-2]))
        self.ffgf_layers = FFGFLayers(channels, pool_size, num_parts, out_dim, resolution)

    def forward(self, x):
        x = self.feature_extractor(x)
        y, feature_matrix = self.ffgf_layers(x)
        return y, feature_matrix


    def forward(self, x):
        x = self.feature_extractor(x)
        y, feature_matrix = self.ffgf_layers(x)
        return y, feature_matrix


class CanopyPatchExtractor(nn.Module):

    def __init__(self, pool_size, resolution, kernel_size, num_rois):
        super(CanopyPatchExtractor, self).__init__()
        self.pool_size = pool_size
        self.unfold = nn.Unfold(kernel_size, 1, 0, (resolution - kernel_size) // 2)
        self.kernel_size = kernel_size
        self.num_rois = num_rois

    def forward(self, x):
        B, C, H, W = x.shape
        outputs = self.unfold(x)
        outputs = outputs.view(B, C, self.kernel_size, self.kernel_size, self.num_rois).permute(4, 0, 1, 2, 3)
        outputs = outputs.contiguous().view(-1, C, self.kernel_size, self.kernel_size)
        outputs = F.interpolate(outputs, size=(self.pool_size, self.pool_size), mode='bilinear', align_corners=False)
        return outputs.view(B, self.num_rois, C, self.pool_size, self.pool_size)

def save_model(model: torch.nn.Module,
               target_dir: str,
               model_name: str):
    # Create target directory
    target_dir_path = Path(target_dir)
    target_dir_path.mkdir(parents=True,
                          exist_ok=True)

    # Create model save path
    assert model_name.endswith(".pth") or model_name.endswith(".pt"), "model_name should end with '.pt' or '.pth'"
    model_save_path = target_dir_path / model_name

    # Save the model state_dict()
    torch.save(obj=model.state_dict(),
               f=model_save_path)

"""
Reference Architecture: DFU Multimodal Multi-Task Network
Simultaneously predicts 4-class DFU pathology (None, Infection, Ischaemia, Both)
and 5-grade ordinal Meggitt-Wagner severity (Grades 0-4).
"""
import torch
import torch.nn as nn
import timm


class DepthFeatureEncoder(nn.Module):
    """Encodes normalized 384x384 monocular DA3 depth maps into 256-d vectors and 12x12 spatial maps."""

    def __init__(self, out_dim=256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.stage1 = nn.Sequential(nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.GELU())
        self.stage2 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1, bias=False), nn.BatchNorm2d(128), nn.GELU())
        self.stage3 = nn.Sequential(nn.Conv2d(128, out_dim, 3, 2, 1, bias=False), nn.BatchNorm2d(out_dim), nn.GELU())
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, depth_maps):
        x = self.stem(depth_maps)
        x = self.stage1(x)
        x = self.stage2(x)
        spatial_depth = self.stage3(x)
        f_depth = self.proj(self.pool(spatial_depth))
        return f_depth, spatial_depth


class SoftSpatialMorphologyModule(nn.Module):
    """
    Learned 2D Soft Spatial Attention Gate:
    Fuses CNN spatial features (1280, 12, 12) and depth spatial maps (256, 12, 12)
    to compute a residual attention gate M_attn in [0, 1]^(12x12) without explicit masks.
    """

    def __init__(self, in_channels=1280 + 256, out_dim=512):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            nn.Linear(1280, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    def forward(self, spatial_rgb, spatial_depth):
        multimodal_spatial = torch.cat([spatial_rgb, spatial_depth], dim=1)
        attn_map = self.attn_net(multimodal_spatial)
        attended = spatial_rgb * (1.0 + attn_map)
        pooled = torch.mean(attended, dim=[2, 3])
        f_morph = self.proj(pooled)
        return f_morph, attn_map


class MultimodalFusionModule(nn.Module):
    """Projects concatenated 2,816-d multimodal embeddings into a shared 1,024-d latent representation."""

    def __init__(self, in_dim=2816, fused_dim=1024, dropout=0.2):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.proj1 = nn.Linear(in_dim, fused_dim)
        self.norm1 = nn.LayerNorm(fused_dim)
        self.act1 = nn.GELU()
        self.dropout = nn.Dropout(dropout)
        self.proj2 = nn.Linear(fused_dim, fused_dim)
        self.norm2 = nn.LayerNorm(fused_dim)
        self.act2 = nn.GELU()

    def forward(self, f_eff, f_beit, f_depth, f_morph):
        concat = torch.cat([f_eff, f_beit, f_depth, f_morph], dim=-1)
        x = self.in_norm(concat)
        x = self.act1(self.norm1(self.proj1(x)))
        x = self.dropout(x)
        return self.act2(self.norm2(self.proj2(x)))


class DFUFinalMultitaskModel(nn.Module):
    """Full Multimodal Multi-Task DFU Network (EfficientNetV2-S + BEiT-Base + DA3 Depth + SSMM)."""

    def __init__(
        self,
        pretrained=False,
        effnet_name="tf_efficientnetv2_s.in21k_ft_in1k",
        beit_name="beit_base_patch16_224.in22k_ft_in22k_in1k",
        fused_dim=1024,
        num_pathology_classes=4,
        num_wagner_grades=5,
    ):
        super().__init__()
        self.effnet = timm.create_model(effnet_name, pretrained=pretrained, num_classes=0)
        self.beit = timm.create_model(beit_name, pretrained=pretrained, num_classes=0)
        self.depth_encoder = DepthFeatureEncoder(out_dim=256)
        self.morphology_module = SoftSpatialMorphologyModule(in_channels=1280 + 256, out_dim=512)
        self.fusion = MultimodalFusionModule(in_dim=2816, fused_dim=fused_dim, dropout=0.2)

        self.pathology_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_pathology_classes),
        )
        self.wagner_head = nn.Sequential(
            nn.Linear(fused_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_wagner_grades),
        )

    def forward(self, rgb_384, rgb_224, depth_384):
        spatial_eff = self.effnet.forward_features(rgb_384)
        f_eff = self.effnet.forward_head(spatial_eff)
        f_beit = self.beit(rgb_224)
        f_depth, spatial_depth = self.depth_encoder(depth_384)
        f_morph, attn_map = self.morphology_module(spatial_eff, spatial_depth)

        z_fused = self.fusion(f_eff, f_beit, f_depth, f_morph)
        pathology_logits = self.pathology_head(z_fused)
        wagner_logits = self.wagner_head(z_fused)
        return pathology_logits, wagner_logits, attn_map, z_fused

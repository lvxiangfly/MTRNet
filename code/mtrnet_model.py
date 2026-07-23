"""
MTRNet architecture -- EXACT mirror of the original project's MultiTaskRiceNet
(train_multitask.py / test_with_vcc.py): ResNet-50 backbone with fc->Identity
and FOUR linear heads (cls / shape / color / loc).

State-dict keys (backbone.*, cls_head.*, shape_head.*, color_head.*, loc_head.*)
match the released checkpoint `multitask_best_model.pth`, so it loads directly.

forward() returns a dict for convenience; the head sizes are 4/3/3/3.
"""
import torch
import torch.nn as nn
from torchvision import models

from expert_matrix import num_classes


class MTRNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        n_cls, n_shape, n_color, n_loc = num_classes()
        try:
            w = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.resnet50(weights=w)
        except Exception:
            self.backbone = models.resnet50(pretrained=pretrained)
        num_ftrs = self.backbone.fc.in_features   # 2048
        self.backbone.fc = nn.Identity()

        # Four heads -- names MUST match the checkpoint
        self.cls_head = nn.Linear(num_ftrs, n_cls)
        self.shape_head = nn.Linear(num_ftrs, n_shape)
        self.color_head = nn.Linear(num_ftrs, n_color)
        self.loc_head = nn.Linear(num_ftrs, n_loc)

    def forward(self, x):
        f = self.backbone(x)              # GAP is inside resnet (avgpool) -> [B,2048]
        return {
            "diagnosis": self.cls_head(f),
            "shape": self.shape_head(f),
            "color": self.color_head(f),
            "location": self.loc_head(f),
        }

    @property
    def gradcam_target_layer(self):
        """Last residual stage; its output is the [B,2048,7,7] map used by Grad-CAM."""
        return self.backbone.layer4

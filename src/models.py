"""
Model architectures for cancer cell detection.

This module contains the Faster R-CNN model with ResNet34 backbone.
"""

import torch
from torchvision import models
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.rpn import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign


def get_model(num_classes, backbone_type='resnet34'):
    """
    Create a Faster R-CNN model for object detection.
    
    Args:
        num_classes: Number of classes (including background)
        backbone_type: Type of backbone to use ('resnet34' or 'resnet_fpn')
    
    Returns:
        FasterRCNN model
    """
    if backbone_type == 'resnet_fpn':
        # Version with Feature Pyramid Network
        from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
        backbone = resnet_fpn_backbone('resnet34', weights='DEFAULT')
        
        model = FasterRCNN(
            backbone=backbone,
            num_classes=num_classes,
            box_detections_per_img=1000
        )
    else:
        # Version with custom anchor generator
        backbone = models.resnet34(weights='DEFAULT')
        backbone = torch.nn.Sequential(*list(backbone.children())[:-2])
        backbone.out_channels = 512
        
        anchor_generator = AnchorGenerator(
            sizes=((8, 16, 32, 64),),
            aspect_ratios=((0.5, 1.0, 2.0),) * 1
        )
        
        roi_pooler = MultiScaleRoIAlign(
            featmap_names=['0'],
            output_size=7,
            sampling_ratio=2
        )
        
        model = FasterRCNN(
            backbone=backbone,
            num_classes=num_classes,
            rpn_anchor_generator=anchor_generator,
            box_roi_pool=roi_pooler,
            box_detections_per_img=1000
        )
    
    return model


def load_model(model_path, num_classes=3, device='cuda', backbone_type='resnet34'):
    """
    Load a trained model from checkpoint.
    
    Args:
        model_path: Path to saved model weights
        num_classes: Number of classes
        device: Device to load model on
        backbone_type: Type of backbone
    
    Returns:
        Loaded model
    """
    model = get_model(num_classes, backbone_type=backbone_type)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    return model


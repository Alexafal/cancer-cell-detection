"""
Utility functions for cancer cell detection.

Contains helper functions for visualization, box processing, and evaluation.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np
import torch
import math


class Function:
    """Utility class for various helper functions."""
    
    @staticmethod
    def parse_bcl6_status(label_str):
        """
        Parse BCL6 status from label string.
        
        Args:
            label_str: Label string containing BCL6 status
        
        Returns:
            int: 1 for BCL6+, 2 for BCL6-, 0 for unknown
        """
        if 'BCL6 +' in label_str:
            return 1  # BCL6+
        elif 'BCL6 -' in label_str:
            return 2  # BCL6−
        else:
            return 0  # unknown
    
    @staticmethod
    def caliper_to_box(x, y, max_caliper, min_caliper):
        """
        Convert caliper measurements to bounding box coordinates.
        
        Args:
            x, y: Center coordinates
            max_caliper: Maximum caliper measurement
            min_caliper: Minimum caliper measurement
        
        Returns:
            list: [x_min, y_min, x_max, y_max]
        """
        half_w = max_caliper / 2
        half_h = min_caliper / 2
        return [x - half_w, y - half_h, x + half_w, y + half_h]


def visualize_predictions(tile_image, prediction, ground_truth=None, 
                          score_threshold=0.4, save_path=None):
    """
    Visualize model predictions on a tile image.
    
    Args:
        tile_image: PIL Image or numpy array
        prediction: Model output with 'boxes', 'labels', and 'scores'
        ground_truth: Optional ground truth annotations
        score_threshold: Threshold to filter predictions
        save_path: Optional path to save the visualization
    """
    if isinstance(tile_image, Image.Image):
        img_array = np.array(tile_image)
    else:
        img_array = tile_image
    
    fig, ax = plt.subplots(1, figsize=(10, 10))
    ax.imshow(img_array)
    
    # Draw ground truth boxes (yellow for label 1, green for label 2, white for unknown)
    if ground_truth is not None:
        boxes_gt = ground_truth['boxes'].cpu().detach().numpy() if isinstance(ground_truth['boxes'], torch.Tensor) else ground_truth['boxes']
        labels_gt = ground_truth['labels'].cpu().detach().numpy() if isinstance(ground_truth['labels'], torch.Tensor) else ground_truth['labels']
        
        for box, label in zip(boxes_gt, labels_gt):
            x1, y1, x2, y2 = box
            color = "yellow" if label == 1 else "green" if label == 2 else "white"
            rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                     linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)
    
    # Draw predicted boxes (red for label 1, blue for label 2, yellow for unknown)
    boxes = prediction['boxes'].cpu().detach().numpy()
    labels = prediction['labels'].cpu().detach().numpy()
    
    if 'scores' in prediction:
        scores = prediction['scores'].cpu().detach().numpy()
    else:
        scores = np.ones(len(boxes))
    
    for box, label, score in zip(boxes, labels, scores):
        if score < score_threshold:
            continue
        
        x_min, y_min, x_max, y_max = box
        rect_w = x_max - x_min
        rect_h = y_max - y_min
        
        color = "red" if label == 1 else "blue" if label == 2 else "yellow"
        rect = patches.Rectangle((x_min, y_min), rect_w, rect_h,
                                 linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
    
    plt.axis('off')
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        plt.close()
    else:
        plt.show()


def deduplicate_boxes(boxes, scores, distance_threshold=20):
    """
    Remove duplicate boxes based on centroid proximity.
    Keeps only the highest-confidence box within each close group.
    
    Args:
        boxes: List of boxes [x1, y1, x2, y2]
        scores: List of confidence scores
        distance_threshold: Maximum distance for duplicates
    
    Returns:
        tuple: (filtered_boxes, filtered_scores)
    """
    if len(boxes) == 0:
        return [], []
    
    boxes = np.array(boxes)
    scores = np.array(scores)
    centroids = np.array([[(x1 + x2) / 2, (y1 + y2) / 2] for x1, y1, x2, y2 in boxes])
    keep_indices = set(range(len(boxes)))
    
    for i in range(len(centroids)):
        if i not in keep_indices:
            continue
        for j in range(i + 1, len(centroids)):
            if j not in keep_indices:
                continue
            dist = math.sqrt((centroids[i][0] - centroids[j][0])**2 + 
                           (centroids[i][1] - centroids[j][1])**2)
            if dist < distance_threshold:
                if scores[i] >= scores[j]:
                    keep_indices.discard(j)
                else:
                    keep_indices.discard(i)
    
    final_boxes = [boxes[i].tolist() for i in sorted(keep_indices)]
    final_scores = [float(scores[i]) for i in sorted(keep_indices)]
    
    return final_boxes, final_scores



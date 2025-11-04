import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np


class Function:
    @staticmethod
    def process_tile_with_csv(tile_image, annotations, output_path):
        # Convert tile_image (PIL.Image) to array
        img_array = np.array(tile_image)
    
        # Set up the plot
        fig, ax = plt.subplots(1)
        ax.imshow(img_array)
    
        # Iterate through annotations and draw bounding boxes
        for _, row in annotations.iterrows():
            x = row['Centroid X pixel']
            y = row['Centroid Y pixel']
            max_c = row['max caliper pixel']
            min_c = row['min caliper pixel']
            label_str = row['class']
            # Square box centered at (x, y) with side = min_caliper
            half_side = min_c / 2
            box = [x - half_side, y - half_side, x + half_side, y + half_side]
            label = Function.parse_bcl6_status(label_str)
    
            # Choose color
            color = "red" if label == 1 else "blue" if label == 0 else "yellow"
    
            # Calculate box dimensions for matplotlib (x, y, width, height)
            rect_x = box[0]
            rect_y = box[1]
            rect_w = min_c  # square, so width = height = min caliper
            rect_h = min_c
    
            # Draw rectangle
            rect = patches.Rectangle((rect_x, rect_y), rect_w, rect_h,
                                     linewidth=2, edgecolor=color, facecolor='none')
            ax.add_patch(rect)

    # Save the image with overlays
            plt.axis('off')
            plt.savefig(output_path, bbox_inches='tight', pad_inches=0)
            plt.close()
            print(f"Processed tile saved to {output_path}")


    @staticmethod
    def process_csv(annotations):
        boxes = []
        labels = []
        for _, row in annotations.iterrows():
            x = row['Centroid X pixel']
            y = row['Centroid Y pixel']
            max_c = row['max caliper pixel']
            min_c = row['min caliper pixel']
            label_str = row['class']
    
            box = Function.caliper_to_box(x, y, max_c, min_c)
            label = Function.parse_bcl6_status(label_str)
            boxes.append(box)
            labels.append(label)

        return boxes, labels

    
    

            

    
    @staticmethod
    def caliper_to_box(x, y, max_caliper, min_caliper):
        half_w = max_caliper / 2
        half_h = min_caliper / 2
        return [x - half_w, y - half_h, x + half_w, y + half_h]

    @staticmethod
    def parse_bcl6_status(label_str):
        if 'BCL6 +' in label_str:
            return 1  # BCL6+
        elif 'BCL6 -' in label_str:
            return 2  # BCL6−
        else:
            return 0  # unknown / skip if needed


# ---------------------------

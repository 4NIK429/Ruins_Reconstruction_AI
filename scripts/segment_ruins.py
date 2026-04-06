import cv2
import torch
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
import os

sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth")

mask_generator = SamAutomaticMaskGenerator(sam)

input_folder = "../data/input_images"
output_folder = "../data/segmented"

os.makedirs(output_folder, exist_ok=True)

for img in os.listdir(input_folder):

    image = cv2.imread(os.path.join(input_folder, img))
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    masks = mask_generator.generate(image_rgb)

    for i, mask in enumerate(masks):

        segmentation = mask['segmentation']

        mask_img = (segmentation * 255).astype("uint8")

        cv2.imwrite(
            os.path.join(output_folder, f"{img}_{i}.png"),
            mask_img
        )

print("Segmentation completed")
from diffusers import StableDiffusionImg2ImgPipeline
import torch
from PIL import Image

pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
).to("cuda")

init_image = Image.open("../data/input_images/ruin.jpg").convert("RGB")

prompt = "ancient roman temple fully restored architecture realistic"

image = pipe(
    prompt=prompt,
    image=init_image,
    strength=0.6,
    guidance_scale=7.5
).images[0]

image.save("../outputs/reconstruction/restored.png")

print("Reconstruction generated")
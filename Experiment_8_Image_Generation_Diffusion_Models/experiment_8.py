from diffusers import StableDiffusionPipeline
import torch

# Load the pre-trained Stable Diffusion pipeline onto the GPU
pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5",
    torch_dtype=torch.float16
)
pipe = pipe.to("cuda")

# Define prompt and generation parameters
prompt = "A futuristic city skyline at sunset, digital art, highly detailed"
image = pipe(
    prompt,
    num_inference_steps=30,
    guidance_scale=7.5
).images[0]

# Save generated image to disk
image.save("generated_city.png")
print("Image generated and saved as generated_city.png")

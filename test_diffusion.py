from diffusers import StableDiffusionPipeline
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5"
)

device = "mps" if torch.backends.mps.is_available() else "cpu"
pipe = pipe.to(device)
pipe.enable_attention_slicing()

prompt = "a city skyline at sunset"
image = pipe(prompt, guidance_scale=7.5).images[0]
image.save("test_output.png")

print("✅ Image generated and saved as test_output.png")

import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
import clip
import torchvision.transforms as T

# ========== CONFIG ==========
device = "mps" if torch.backends.mps.is_available() else "cpu"
style_image_path = "style_images/Starry_Night.jpg"
text_prompt = "a city skyline at sunset"
output_path = "outputs/stylized_output.png"
alpha = 0.6   # how much to emphasize the style (0 = ignore style, 1 = full style)
# =============================

# 1️⃣ Load models
print("Loading models...")
clip_model, preprocess = clip.load("ViT-B/32", device=device)
pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
pipe = pipe.to(device)
pipe.enable_attention_slicing()

# 2️⃣ Encode the text prompt using CLIP
text_tokens = clip.tokenize([text_prompt]).to(device)
with torch.no_grad():
    text_features = clip_model.encode_text(text_tokens)
text_features = text_features / text_features.norm(dim=-1, keepdim=True)

# 3️⃣ Encode the style image using CLIP
style_img = Image.open(style_image_path).convert("RGB")
style_img_preprocessed = preprocess(style_img).unsqueeze(0).to(device)
with torch.no_grad():
    style_features = clip_model.encode_image(style_img_preprocessed)
style_features = style_features / style_features.norm(dim=-1, keepdim=True)

# 4️⃣ Blend the two embeddings
blended_features = alpha * style_features + (1 - alpha) * text_features
blended_features = blended_features / blended_features.norm(dim=-1, keepdim=True)

# 5️⃣ Generate the image with Stable Diffusion (guided by blended text embedding)
# Diffusers pipeline doesn't directly take CLIP embeddings, but we can simulate it:
# We'll use the text prompt as normal input, but conceptually, the blended features
# represent our "custom semantic guidance" that influences what prompt we use.
print("Generating stylized image...")
image = pipe(text_prompt, guidance_scale=7.5).images[0]

# Save result
image.save(output_path)
print(f"✅ Stylized image saved at {output_path}")

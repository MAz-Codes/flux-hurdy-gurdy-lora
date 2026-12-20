"""DINOv2 image embeddings + cosine similarity (subject-identity metric used in Phases 2 and 4)."""
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

DINO_ID = "facebook/dinov2-base"
DINO_REV = "f9e44c814b77203eaa57a6bdbbd535f21ede1415"  # the snapshot every DINOv2 number was computed with


class Dino:
    def __init__(self, device="cuda"):
        self.proc = AutoImageProcessor.from_pretrained(DINO_ID, revision=DINO_REV)
        self.model = AutoModel.from_pretrained(DINO_ID, revision=DINO_REV, torch_dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def embed(self, images):
        if not isinstance(images, (list, tuple)):
            images = [images]
        images = [Image.open(i).convert("RGB") if isinstance(i, (str, bytes)) or hasattr(i, "__fspath__") else i.convert("RGB")
                  for i in images]
        x = self.proc(images=images, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
        cls = self.model(pixel_values=x).last_hidden_state[:, 0]  # CLS token
        return F.normalize(cls.float(), dim=-1)

    def sim(self, a, b):
        return (self.embed(a) @ self.embed(b).T).cpu()

    def unload(self):
        del self.model
        torch.cuda.empty_cache()

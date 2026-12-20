"""Local VLM: Qwen3-VL-4B-Instruct, loaded from the FLUX 3 Klein Base snapshot's
text_encoder/ folder (Apache-2.0, already on disk, ~9 GB bf16, fits in 16 GB).
Greedy decoding so answers are reproducible. Call unload() before training."""
import gc, os
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "black-forest-labs/flux-3-image-klein-base"


def te_dir():
    base = os.path.join(ROOT, ".hf-cache", "models--" + REPO.replace("/", "--"))
    commit = open(os.path.join(base, "refs", "main")).read().strip()
    return os.path.join(base, "snapshots", commit, "text_encoder"), commit


class VLM:
    def __init__(self, max_pixels=1024 * 1024):
        path, self.commit = te_dir()
        self.model_id = f"Qwen3-VL-4B-Instruct ({REPO}@{self.commit[:12]}/text_encoder)"
        self.proc = AutoProcessor.from_pretrained(path)
        if hasattr(self.proc, "image_processor") and hasattr(self.proc.image_processor, "max_pixels"):
            self.proc.image_processor.max_pixels = max_pixels
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, device_map={"": "cuda"}).eval()

    @torch.no_grad()
    def ask(self, image, question, max_new_tokens=8):
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        msgs = [{"role": "user", "content": [{"type": "image", "image": image},
                                             {"type": "text", "text": question}]}]
        inputs = self.proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt").to("cuda")
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                      skip_special_tokens=True)[0].strip()

    def yes_no(self, image, question):
        a = self.ask(image, question + " Answer with one word: yes or no.", max_new_tokens=3)
        return a.lower().startswith("yes"), a

    def unload(self):
        del self.model, self.proc
        gc.collect(); torch.cuda.empty_cache()

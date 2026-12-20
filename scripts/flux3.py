"""Two-stage loader for FLUX 3 Image Klein (base or distilled) on a 16 GB GPU.

Stage 1  encode():  Qwen3-VL text encoder on the GPU, encode every prompt, then free it.
Stage 2  denoiser:  FP8 (fp8r) transformer + VAE stay resident on the GPU; nothing is swapped per step.

Why not diffusers' auto CPU offload: on this machine it ran at ~17 s/step with constant PCIe traffic,
and the run ended in a GPU fault (Xid 79). The prompt-upsampler block is removed because
prompts are already full scene captions.
"""
import gc
import subprocess

import torch
from diffusers import BFLQuantizationConfig, Flux3Transformer2DModel, ModularPipeline
from huggingface_hub import hf_hub_download

REPOS = {
    "base": "black-forest-labs/flux-3-image-klein-base",
    "distilled": "black-forest-labs/flux-3-image-klein",
}


def gpu_preflight():
    """Refuse to start if the GPU has already fallen off the bus this boot (Xid 79 needs a reboot)."""
    log = subprocess.run(["journalctl", "-k", "-b", "-q", "--no-pager", "-g", "Xid"],
                         capture_output=True, text=True).stdout
    if "Xid" in log:
        raise SystemExit("GPU reported an Xid error this boot:\n" + log[-2000:] + "\nReboot before using the GPU.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available.")


def _free():
    gc.collect()
    torch.cuda.empty_cache()


class Flux3:
    def __init__(self, which="distilled", fp8=True):
        gpu_preflight()
        self.which, self.repo, self.fp8 = which, REPOS[which], fp8
        self.blocks = ModularPipeline.from_pretrained(self.repo).blocks
        self.blocks.sub_blocks.pop("prompt_upsampler")
        self.te_block = self.blocks.sub_blocks.pop("text_encoder")
        self.te_outputs = [o.name for o in self.te_block.intermediate_outputs]
        self.pipe = None

    # ---- stage 1 -------------------------------------------------------------------------------
    @torch.no_grad()
    def encode(self, prompts):
        """Returns a list of dicts of CPU tensors (prompt_embeds, and negative embeds for base)."""
        te = self.te_block.init_pipeline(self.repo)
        # straight to the GPU: avoids a second full copy of the 8.8 GB encoder in system RAM
        te.load_components(dtype=torch.bfloat16, device_map={"text_encoder": "cuda"})
        te.to("cuda")
        out = []
        for p in prompts:
            kw = {"negative_prompt": ""} if self.which == "base" else {}  # base uses CFG: empty unconditional prompt
            r = te(prompt=p, output=self.te_outputs, **kw)
            if not isinstance(r, dict):
                r = {self.te_outputs[0]: r}
            out.append({k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in r.items()})
        te.to("cpu")
        del te
        _free()
        return out

    # ---- stage 2 -------------------------------------------------------------------------------
    def load_denoiser(self):
        pipe = self.blocks.init_pipeline(self.repo)
        if self.fp8:
            ckpt = hf_hub_download(self.repo, "variants/fp8r/model.safetensors")
            transformer = Flux3Transformer2DModel.from_single_file(
                ckpt, config=self.repo, subfolder="transformer",
                quantization_config=BFLQuantizationConfig(compute_dtype=torch.bfloat16),
                dtype=torch.bfloat16)
            names = [n for n in pipe.pretrained_component_names if n != "transformer"]
            pipe.load_components(names=names, dtype={"vae": torch.float32, "default": torch.bfloat16})
            pipe.update_components(transformer=transformer)
        else:
            pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
        pipe.to("cuda")
        self.pipe = pipe
        _free()
        return pipe

    # ---- LoRA ----------------------------------------------------------------------------------
    def set_lora(self, path=None, strength=0.0):
        """Activate one LoRA file at `strength`; path None or strength 0 = plain base model.
        ai-toolkit saves keys as `diffusion_model.*`; diffusers' Flux3LoraLoaderMixin converts them."""
        from pathlib import Path
        from diffusers.loaders.lora_pipeline import Flux3LoraLoaderMixin
        if self.pipe is None:
            self.load_denoiser()
        t = self.pipe.transformer
        loaded = getattr(self, "_adapters", set())
        if path is None or strength == 0:
            if loaded:
                t.disable_lora()
            return
        name = Path(path).stem.replace(".", "_")
        if name not in loaded:
            sd = Flux3LoraLoaderMixin.lora_state_dict(str(path))
            sd = sd[0] if isinstance(sd, tuple) else sd
            t.load_lora_adapter(sd, prefix="transformer", adapter_name=name)
            loaded.add(name)
            self._adapters = loaded
        t.enable_lora()
        t.set_adapters([name], [float(strength)])

    @torch.no_grad()
    def generate(self, emb, seed, height=1024, width=1024, steps=None, image=None):
        if self.pipe is None:
            self.load_denoiser()
        kw = {k: (v.to("cuda") if torch.is_tensor(v) else v) for k, v in emb.items()}
        kw.update(generator=torch.Generator().manual_seed(seed), height=height, width=width, output="images")
        if steps is not None:
            kw["num_inference_steps"] = steps
        if image is not None:
            kw["image"] = image
        return self.pipe(**kw)[0]

    # ---- research record ------------------------------------------------------------------------
    def settings(self, steps=None):
        """Effective sampling settings for experiments/generations.jsonl."""
        sched = None
        for name in ("scheduler",):
            comp = getattr(self.pipe, name, None) if self.pipe is not None else None
            if comp is not None:
                shift = getattr(getattr(comp, "config", None), "shift", None)
                sched = f"{type(comp).__name__}(shift={shift})" if shift is not None else type(comp).__name__
        guider = getattr(self.pipe, "guider", None) if self.pipe is not None else None
        guidance = getattr(guider, "guidance_scale", None) if guider is not None else None
        default_steps = 50 if self.which == "base" else 16
        return dict(steps=steps or default_steps, guidance=guidance, scheduler=sched, model_repo=self.repo,
                    transformer="fp8r" if self.fp8 else "bf16")

    def generate_logged(self, emb, seed, file, prompt, height=1024, width=1024, steps=None, image=None,
                        references=None, experiment=None, lora=None, lora_strength=0.0, extra=None):
        """generate(), save to `file`, and append the record to experiments/generations.jsonl."""
        import time
        from pathlib import Path
        from explog import log_generation
        t = time.time()
        img = self.generate(emb, seed, height=height, width=width, steps=steps, image=image)
        Path(file).parent.mkdir(parents=True, exist_ok=True)
        img.save(file)
        s = self.settings(steps)
        log_generation(file=file, prompt=prompt, seed=seed, width=width, height=height, references=references,
                       gen_s=round(time.time() - t, 1), experiment=experiment, lora=lora,
                       lora_strength=lora_strength, extra=extra, **s)
        return img

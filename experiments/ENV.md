# Environment

Recorded: 2026-12-20T14:12:13-07:00

| Item | Value |
|---|---|
| GPU, driver, VRAM | NVIDIA GeForce RTX 5080, 595.112.07, 16303 MiB |
| CUDA (driver API) | 13.2 |
| OS kernel | Linux 7.0.0-48-generic |
| CPU | AMD Ryzen 5 7600 6-Core Processor |
| RAM | 30 GB |
| .venv-train torch, CUDA, capability | 2.11.0+cu128 12.8 (12, 0) |
| .venv-aitk torch, CUDA | 2.11.0+cu128 12.8 |
| Repo git commit | f6a756601baf876ee4bd14fba0b7fbb36caf66ae |
| ai-toolkit commit | e49a068ba7a6faa1a427bf25d95088add2d3cbd3 |

## Model revisions (Hugging Face commit of the local snapshot)

| Repo | Commit |
|---|---|
| black-forest-labs/flux-3-image-klein-base | 617a460237d514f6affc64684ca4e7fb2edecd5c |
| black-forest-labs/flux-3-image-klein | 3b767ff9b5261d71645e2ec49d87d298d955238d |
| facebook/dinov2-base | f9e44c814b77203eaa57a6bdbbd535f21ede1415 |
| openai/clip-vit-large-patch14 | 32bd64288804d66eefd0ccbe215aa642df71cc41 |

## pip freeze: .venv-train (inference, data, evaluation)

```
accelerate==1.16.0
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
bitsandbytes==0.51.0
certifi==2026.11.20
charset-normalizer==3.5.3
click==8.5.1
contourpy==1.3.3
cuda-bindings==12.9.7
cuda-pathfinder==1.6.0
cuda-toolkit==12.8.1
cycler==0.12.1
diffusers @ git+https://github.com/huggingface/diffusers.git@0a0bdb377aa7716a1f5033faaa370c088f6903a8
fastapi==0.168.3
filelock==4.6.1
fonttools==4.69.1
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.1
httpx2==2.18.1
huggingface-hub==2.8.0
idna==3.22
importlib-metadata==10.2.0
jinja2==3.1.6
kernels==0.19.3
kiwisolver==1.5.1
lazy-importer==0.1.0
markdown-it-py==4.4.0
markupsafe==3.0.3
matplotlib==3.11.2
mdurl==0.1.2
mpmath==1.3.0
networkx==3.6.1
numpy==2.4.6
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.19.0.56
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.28.9
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
opentelemetry-api==1.46.2
packaging==26.4
peft==0.22.0
pillow==13.0.0
psutil==7.2.2
pydantic==2.14.4
pydantic-core==2.50.5
pygments==2.21.0
pyparsing==3.3.4
python-dateutil==4.0.0
pyyaml==6.0.5
regex==2026.12.19
requests==2.34.2
rich==15.0.0
safetensors==0.8.0
scipy==1.17.1
sentencepiece==0.2.3
setuptools==78.1.0
shellingham==1.5.4
starlette==1.11.2
sympy==1.14.0
tokenizers==0.23.3
tomlkit==0.15.3
torch==2.11.0+cu128
torchvision==0.26.0+cu128
tqdm==4.70.2
transformers==5.27.1
triton==3.6.0
truststore==0.10.5
typer==0.29.5
typing-extensions==4.16.0
typing-inspection==0.4.5
tzdata==2026.6
urllib3==2.8.1
uvicorn==0.58.0
zipp==4.1.2
```

## pip freeze: .venv-aitk (training, ostris/ai-toolkit)

```
absl-py==2.5.1
accelerate==1.16.0
albucore==0.0.16
albumentations==1.4.15
annotated-doc==0.0.7
annotated-types==0.8.0
anyio==4.16.0
audioread==3.1.0
av==16.0.1
bitsandbytes==0.51.0
brotli==1.2.1
certifi==2026.11.20
cffi==2.1.1
charset-normalizer==3.5.3
click==8.5.1
cloudpickle==3.1.3
contourpy==1.3.3
controlnet-aux==0.0.10
cuda-bindings==12.9.7
cuda-pathfinder==1.6.0
cuda-toolkit==12.8.1
cycler==0.12.1
decorator==5.3.2
diffusers @ git+https://github.com/huggingface/diffusers.git@c943837899b16cbae2f619b8dd4f7bb6f07dd81a
einops==0.8.2
eval-type-backport==0.4.0
fastapi==0.168.3
filelock==4.6.1
flatten-json==0.1.14
fonttools==4.69.1
fsspec==2026.9.0
ftfy==6.3.1
gradio==6.34.0
gradio-client==2.7.2
groovy==0.1.2
grpcio==1.86.1
h11==0.16.0
hf-gradio==0.4.1
hf-transfer==0.1.9
hf-xet==1.8.2
httpcore==1.0.9
httpx==0.29.0
huggingface-hub==1.23.0
idna==3.22
imageio==2.38.2
importlib-metadata==10.2.0
invisible-watermark==0.2.0
jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
kornia==0.9.2
kornia-rs==0.2.0
lazy-importer==0.1.0
lazy-loader==0.6
librosa==0.11.0
llvmlite==0.50.0
lpips==0.1.4
lycoris-lora==1.8.3
markdown==3.11.4
markdown-it-py==4.4.0
markupsafe==3.0.3
matplotlib==3.10.1
mdurl==0.1.2
meteorjson==3.13.0
mpmath==1.3.0
msgpack==1.2.4
mutagen==1.47.0
narwhals==2.31.0
networkx==3.6.1
ninja==1.13.2
numba==0.68.1
numpy==1.26.4
nvidia-cublas-cu12==12.8.4.1
nvidia-cuda-cupti-cu12==12.8.90
nvidia-cuda-nvrtc-cu12==12.8.93
nvidia-cuda-runtime-cu12==12.8.90
nvidia-cudnn-cu12==9.19.0.56
nvidia-cufft-cu12==11.3.3.83
nvidia-cufile-cu12==1.13.1.3
nvidia-curand-cu12==10.3.9.90
nvidia-cusolver-cu12==11.7.3.90
nvidia-cusparse-cu12==12.5.8.93
nvidia-cusparselt-cu12==0.7.1
nvidia-nccl-cu12==2.28.9
nvidia-nvjitlink-cu12==12.8.93
nvidia-nvshmem-cu12==3.4.5
nvidia-nvtx-cu12==12.8.90
omegaconf==2.4.0
open-clip-torch==3.3.0
opencv-python==4.11.0.86
opencv-python-headless==4.11.0.86
opentelemetry-api==1.46.2
optimum-quanto==0.2.4
oyaml==1.0
packaging==26.4
pandas==3.0.6
peft==0.18.1
pillow==13.0.0
platformdirs==4.16.0
pooch==1.9.0
prodigyopt==1.1.2
protobuf==7.37.1
psutil==7.2.2
pycparser==3.12
pydantic==2.14.4
pydantic-core==2.50.5
pydub==0.25.1
pygments==2.21.0
pyparsing==3.3.4
python-dateutil==4.0.0
python-dotenv==1.2.4
python-multipart==0.0.37
python-slugify==9.2.1
pytorch-fid==0.3.0
pytorch-wavelets==1.3.0
pytz==2026.6
pywavelets==1.9.0
pyyaml==6.0.5
regex==2026.12.19
requests==2.34.2
rich==15.0.0
safehttpx==0.1.9
safetensors==0.9.0rc1
scikit-image==0.26.0
scikit-learn==1.9.1
scipy==1.12.0
semantic-version==2.10.0
sentencepiece==0.2.3
setuptools==78.1.0
shellingham==1.5.4
six==1.17.0
soundfile==0.14.0
soxr==1.2.0
starlette==1.11.2
sympy==1.14.0
tensorboard==2.22.0
tensorboard-data-server==0.7.2
text-unidecode==1.3
threadpoolctl==3.8.0
tifffile==2026.3.3
timm==1.0.22
tokenizers==0.22.2
toml==0.10.2
tomlkit==0.14.0
torch==2.11.0+cu128
torchao==0.10.0+cu128
torchaudio==2.11.0+cu128
torchcodec==0.15.0
torchvision==0.26.0+cu128
tqdm==4.70.2
transformers==5.5.3
triton==3.6.0
typer==0.29.5
typing-extensions==4.16.0
typing-inspection==0.4.5
tzdata==2026.6
urllib3==2.8.1
uvicorn==0.58.0
wcwidth==0.9.6
werkzeug==3.1.9
zipp==4.1.2
```

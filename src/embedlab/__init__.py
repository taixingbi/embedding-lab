import os
# Fail loudly on unsupported MPS ops instead of silently running them on the CPU.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

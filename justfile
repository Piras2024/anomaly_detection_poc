# Watch GPU VRAM + utilization live (Ctrl+C to stop)
watch_gpu:
    watch -n 1 "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv"

# Watch system RAM usage live (Ctrl+C to stop)
watch_ram:
    watch -n 1 "free -h"

# Run the bank-identity test suite (offline stand-in runner; see tests/mini_pytest.py)
test:
    /home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests

# Probe peak VRAM of the configured forward/k-NN/coreset caps per design
# (synthetic batches; run with the GPU idle or the OOM rows are only a maybe)
probe_vram:
    /home/matteopiras/miniconda3/envs/anomaly-poc/bin/python probe_vram.py

# Watch GPU VRAM + utilization live (Ctrl+C to stop)
watch_gpu:
    watch -n 1 "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv"

# Run the bank-identity test suite (offline stand-in runner; see tests/mini_pytest.py)
test:
    /home/matteopiras/miniconda3/envs/anomaly-poc/bin/python tests/mini_pytest.py tests

#!/bin/bash
#SBATCH --job-name=gpu_check
#SBATCH --output=/home/alkhudmk/ai4sports_semester2/logs/train/%x_%j.out
#SBATCH --gres=gpu:1
#SBATCH --constraint=v100|a100
#SBATCH --time=00:30:00
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
# Confirms CUDA works in the osl_gpu env and times one B9 training step at full batch.
cd /home/alkhudmk/ai4sports_semester2/headers
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
/ibex/user/alkhudmk/envs/osl_gpu/bin/python - <<'PY'
import time, torch, models
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
dev = "cuda"
for name, N, Fd, B in [("b9", 143, 21, 64), ("b5", 30, 12, 64), ("b7", 120, 13, 64)]:
    m = models.MODELS[name](N, Fd, num_out=8).to(dev)
    x = torch.randn(B, 64, N, Fd, device=dev); raw = x.clone(); raw[..., :2] *= 20
    mask = torch.rand(B, 64, N, device=dev) > 0.05
    opt = torch.optim.AdamW(m.parameters(), 1e-3)
    torch.cuda.reset_peak_memory_stats()
    for i in range(6):
        if i == 2: torch.cuda.synchronize(); t0 = time.time()
        loss = m(x, mask, raw=raw).square().mean() + (m.aux_loss() if hasattr(m, "aux_loss") else 0)
        opt.zero_grad(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(f"{name}: {(time.time()-t0)/4:.2f} s/iter at batch {B}, peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB", flush=True)
    del m, x, raw, mask, opt; torch.cuda.empty_cache()
PY

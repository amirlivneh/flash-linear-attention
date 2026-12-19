#!/bin/bash
mkdir -p /workspace/out && cd /workspace/out
python -m http.server 8000 >/dev/null 2>&1 &
exec > >(tee -a /workspace/out/log.txt) 2>&1
export FLA_CACHE_RESULTS=0
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
pip install -q einops transformers 2>&1 | tail -1
cd /workspace
RAW=https://raw.githubusercontent.com/amirlivneh/flash-linear-attention/primer-assets/wall-attn-strong-decay-forward/gpu
for f in bench5.py variants.tar.gz; do curl -sfL $RAW/$f -o $f; done
tar xzf variants.tar.gz
git clone -q --depth 1 -b fix-wall-attn-strong-decay-forward https://github.com/amirlivneh/flash-linear-attention base
for vname in A_main B_fix X_twopass; do
  cp -r base fla-$vname; cp variants/$vname.py fla-$vname/fla/ops/wall_attn/parallel.py
  echo "=== VARIANT $vname $(date -u +%T)"
  (cd fla-$vname && PYTHONPATH=$PWD python /workspace/bench5.py /workspace/out/b5-$vname.json 2>&1 | grep -E "^(check|bench|  best|Trace|.*Error)")
done
(cd fla-X_twopass && PYTHONPATH=$PWD timeout 900 python -m pytest -q tests/ops/test_wall_attn.py -k "strong_decay or test_parallel" 2>&1 | tail -3)
echo "=== ALLDONE $(date -u +%T)"
sleep infinity

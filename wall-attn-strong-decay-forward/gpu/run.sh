#!/bin/bash
mkdir -p /workspace/out && cd /workspace/out
python -m http.server 8000 >/dev/null 2>&1 &
exec > >(tee -a /workspace/out/log.txt) 2>&1
set -x
nvidia-smi --query-gpu=name,driver_version --format=csv
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
pip install -q einops transformers pytest 2>&1 | tail -2
cd /workspace
RAW=https://raw.githubusercontent.com/amirlivneh/flash-linear-attention/primer-assets/wall-attn-strong-decay-forward/gpu
for f in bench.py wall_forward_repro.py; do curl -sfL $RAW/$f -o $f; done
git clone -q --depth 1 -b main https://github.com/amirlivneh/flash-linear-attention fla-main
git clone -q --depth 1 -b fix-wall-attn-strong-decay-forward https://github.com/amirlivneh/flash-linear-attention fla-fix
git -C fla-main log --oneline -1; git -C fla-fix log --oneline -1
cp fla-fix/tests/ops/test_wall_attn.py fla-main/tests/ops/test_wall_attn_newtest.py
echo "=== STEP repro main"; (cd fla-main && PYTHONPATH=$PWD python /workspace/wall_forward_repro.py) > out/repro-main.txt 2>&1; tail -3 out/repro-main.txt
echo "=== STEP repro fix";  (cd fla-fix && PYTHONPATH=$PWD python /workspace/wall_forward_repro.py) > out/repro-fix.txt 2>&1; tail -3 out/repro-fix.txt
echo "=== STEP newtest main"; (cd fla-main && PYTHONPATH=$PWD timeout 1800 python -m pytest -q tests/ops/test_wall_attn_newtest.py -k strong_decay -p no:cacheprovider) > out/newtest-main.txt 2>&1; tail -5 out/newtest-main.txt
echo "=== STEP bench main"; (cd fla-main && PYTHONPATH=$PWD python /workspace/bench.py /workspace/out/bench-main.json) > out/bench-main.txt 2>&1; cat out/bench-main.txt | tail -8
echo "=== STEP bench fix";  (cd fla-fix && PYTHONPATH=$PWD python /workspace/bench.py /workspace/out/bench-fix.json) > out/bench-fix.txt 2>&1; cat out/bench-fix.txt | tail -8
echo "=== STEP tests fix"; (cd fla-fix && PYTHONPATH=$PWD timeout 3600 python -m pytest -q tests/ops/test_wall_attn.py -p no:cacheprovider) > out/tests-fix.txt 2>&1; tail -5 out/tests-fix.txt
echo "=== STEP tests main"; (cd fla-main && PYTHONPATH=$PWD timeout 3600 python -m pytest -q tests/ops/test_wall_attn.py -p no:cacheprovider) > out/tests-main.txt 2>&1; tail -5 out/tests-main.txt
echo DONE > out/DONE
sleep infinity

#!/bin/bash
mkdir -p /workspace/out && cd /workspace/out
python -m http.server 8000 >/dev/null 2>&1 &
exec > >(tee -a /workspace/out/log.txt) 2>&1
set -x
export FLA_CACHE_RESULTS=0
nproc; nvidia-smi --query-gpu=name --format=csv
python -c "import torch, triton; print('torch', torch.__version__, 'triton', triton.__version__)"
pip install -q einops transformers pytest 2>&1 | tail -1
cd /workspace
RAW=https://raw.githubusercontent.com/amirlivneh/flash-linear-attention/primer-assets/wall-attn-strong-decay-forward/gpu
for f in bench2.py wall_forward_repro.py variants.tar.gz; do curl -sfL $RAW/$f -o $f; done
tar xzf variants.tar.gz
git clone -q --depth 1 -b fix-wall-attn-strong-decay-forward https://github.com/amirlivneh/flash-linear-attention base
VARS=$(ls variants | sed 's/\.py$//')
for vname in $VARS; do cp -r base fla-$vname; cp variants/$vname.py fla-$vname/fla/ops/wall_attn/parallel.py; done
echo "=== PHASE warm"; date
for vname in $VARS; do (cd fla-$vname && PYTHONPATH=$PWD python /workspace/bench2.py /dev/null warm > /workspace/out/warm-$vname.txt 2>&1) & done; wait; date
echo "=== PHASE bench"
for vname in $VARS; do (cd fla-$vname && PYTHONPATH=$PWD python /workspace/bench2.py /workspace/out/bench-$vname.json > /workspace/out/bench-$vname.txt 2>&1); tail -7 out/bench-$vname.txt 2>/dev/null; cat /workspace/out/bench-$vname.txt | grep median; done; date
echo "=== PHASE repro"
for vname in B_fix C_fix_cheapcheck E_chunk16; do (cd fla-$vname && PYTHONPATH=$PWD python /workspace/wall_forward_repro.py > /workspace/out/repro-$vname.txt 2>&1) & done; wait
for vname in B_fix C_fix_cheapcheck E_chunk16; do tail -1 out/repro-$vname.txt; done; date
echo "=== PHASE tests"
for vname in E_chunk16 C_fix_cheapcheck; do (cd fla-$vname && PYTHONPATH=$PWD timeout 5400 python -m pytest -q tests/ops/test_wall_attn.py -k "test_parallel or decode" -p no:cacheprovider > /workspace/out/tests-$vname.txt 2>&1) & done; wait
for vname in E_chunk16 C_fix_cheapcheck; do tail -2 out/tests-$vname.txt; done; date
echo ALLDONE > /workspace/out/DONE
sleep infinity

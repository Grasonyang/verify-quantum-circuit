"""對照組：原封不動跑現有的 gpu_train.py（DF 起點 + scipy L-BFGS-B），只多加 GPU 記憶體上限。

用法：.venv/bin/python tools/dfthcsos/fit2_structured/run_baseline.py --R 9 --B 127 --C 45 --steps 20000 \
        --chunk 1000 --out out/fit2_structured/baseline.npz --json out/fit2_structured/baseline.jsonl
"""

import core

core.setup_gpu()
import gpu_train  # noqa: E402

gpu_train.main()

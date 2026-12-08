# GPU 叢集：k3d + HAMi

本專案的叢集叫 `verify-quantum-circuit`（context `k3d-verify-quantum-circuit`），跑在 gx10 的單張 GB10 上，用 HAMi 切分 GPU。腳本沿用 `~/Documents/queue-aware-vgpu`，那邊已在同一台機器驗證過。

## 建立

原版 `rancher/k3s` 映像不行：它的 containerd 沒有 `nvidia-container-runtime`，HAMi device-plugin 找不到卡。一定要用 GPU 版映像並加上 `--gpus all`。

```bash
# 映像不存在時才需要建（約 1.5 GB）
~/Documents/queue-aware-vgpu/scripts/build-k3d-gpu-image.sh
k3d cluster create verify-quantum-circuit --image queue-aware-vgpu/k3s-gpu:v1.35.5-k3s1 --gpus all --wait
~/Documents/queue-aware-vgpu/scripts/deploy-hami.sh --cluster verify-quantum-circuit
```

`deploy-hami.sh` 會把節點加上 `gpu=on` 標籤，並用 `scripts/deploy/hami-values.yaml` 安裝 HAMi 2.10.0。GB10 是統一記憶體，NVML 回報不出正常的顯存大小，所以設定寫死 `preConfiguredDeviceMemory: 131072` 和 `deviceSplitCount: 10`。叢集若加了 agent 節點，要用 `--node` 指定 GPU 節點。

## 驗證

```bash
kubectl apply -f ~/Documents/queue-aware-vgpu/tests/fixtures/workloads/hami-gpu-smoke.yaml
kubectl -n research logs hami-gpu-smoke   # nvidia-smi -L 印出 GB10 就是接通
```

GPU Pod 在 `resources.limits` 寫 `nvidia.com/gpu: 1`，可再加上 `nvidia.com/gpumem`（MiB）和 `nvidia.com/gpucores`（百分比）。

## 踩雷

- 同時開兩個都裝了 HAMi 的叢集（例如 queue-aware-vgpu 的 `gx10`），兩邊的配額互不可見，實際上會搶同一張卡。
- 記憶體上限測試只在租用機器上做，見 `AGENTS.md` 的 GB10 安全規則。

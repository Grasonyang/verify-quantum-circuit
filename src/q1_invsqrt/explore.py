# 入門：打開官方範例電路看看，再自己做一個小電路。
#
# 每個 `# %%` 是一格。游標放在格子裡按 Shift+Enter，就會在右邊的
# Interactive 視窗執行這一格；變數會留著，下一格可以直接用。
#
# 注意：不要在這裡載入 dqi 的範例電路（886 MB，載入後約 9.3 GB）。
# dqi 一律用 scripts/verify.sh dqi 跑。

# %% 匯入套件
from pathlib import Path

import kickmix as km
import matplotlib.pyplot as plt

DATA = Path.home() / ".datasets/google-vqcc/data"
print(DATA.exists())  # True 表示找得到比賽資料

# %% 載入官方的 invsqrt 範例提交
circuit = km.Circuit.from_file(DATA / "sample_submission/invsqrt.kmb")

print("qubit 數：", circuit.num_qubits)
print("reaction depth：", circuit.reaction_depth())

# %% 這個電路用了哪些閘、各幾個
stats = circuit.operation_statistics()

# stats 用起來像 dict：名稱 → 次數。sorted 依次數由大到小排。
for name, count in sorted(stats.items(), key=lambda item: -item[1]):
    print(f"{name:16} {count}")

print("Toffoli 類的閘：", stats.num_toffoli_like)

# %% 畫成長條圖
names = [name for name, count in stats.items()]
counts = [count for name, count in stats.items()]

plt.figure(figsize=(8, 3))
plt.bar(names, counts)
plt.xticks(rotation=60, ha="right")
plt.ylabel("count")
plt.title("invsqrt sample submission")
plt.tight_layout()
plt.show()

# %% 自己做一個小電路：a 與 b 都是 1 時，把 t 翻成 1（一個 Toffoli）
builder = km.CircuitBuilder()
a = builder.create_quantum_register(1, "a")
b = builder.create_quantum_register(1, "b")
t = builder.create_quantum_register(1, "t")

builder.x(a)  # 把 a 設成 1
builder.x(b)  # 把 b 設成 1
builder.ccx(a, b, t)

small = builder.finish_circuit()
print(small.text_diagram())

# %% 模擬這個小電路，讀出 t
simulator = km.Simulator(batch_size=1)
simulator.do(small)
print("t =", simulator.read_within_shot(t[0], shot_index=0))  # 預期 True

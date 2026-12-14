"""先載入本機（aarch64）的 kickmix，再執行原作者的進入點腳本。

用法：python -I -B run_entry.py <entry.py> [entry 的參數...]
原因：官方 kickmix.so 是 x86-64；原始碼會把官方資料夾插到 sys.path 最前面再 import kickmix，
先 import 一次，之後就都拿到 sys.modules 裡這一份。
"""
import runpy
import sys

import kickmix  # noqa: F401  先佔住 sys.modules['kickmix']

entry = sys.argv[1]
sys.argv = [entry] + sys.argv[2:]
runpy.run_path(entry, run_name='__main__')

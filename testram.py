import os
import psutil
import platform

p = psutil.Process(os.getpid())

print("PID:", p.pid)
print("Python RAM:", round(p.memory_info().rss / 1024**3, 3), "GB")
print("System RAM:", round(psutil.virtual_memory().total / 1024**3, 2), "GB")
print("Available RAM:", round(psutil.virtual_memory().available / 1024**3, 2), "GB")
print("OS:", platform.platform())
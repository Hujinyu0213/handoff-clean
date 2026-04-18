import torch, platform, sys
print('Python:', sys.version)
print('PyTorch:', torch.__version__)
print('CUDA:', torch.version.cuda)
print('OS:', platform.system(), platform.release(), platform.version())
import psutil
ram = round(psutil.virtual_memory().total / 1024**3, 1)
print('RAM:', ram, 'GB')
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f'GPU {i}: {p.name}, VRAM: {round(p.total_memory/1024**3,1)} GB')

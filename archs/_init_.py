import importlib
import os
from os import path as osp
arch_folder = osp.dirname(osp.abspath(__file__))
try:
    from basicsr.utils import scandir
    arch_filenames = [
        osp.splitext(osp.basename(v))[0]
        for v in scandir(arch_folder)
        if v.endswith('_arch.py')
    ]
except ImportError:
    arch_filenames = [
        osp.splitext(v)[0]
        for v in sorted(os.listdir(arch_folder))
        if v.endswith('_arch.py')
    ]
# Import all architecture modules so they register when BasicSR is installed
_arch_modules = [
    importlib.import_module(f'archs.{file_name}')
    for file_name in arch_filenames
]

"""GPU abstraction helpers: CuPy (preferred) and NumPy fallback, PyTorch helpers if needed."""
import logging

logger = logging.getLogger('aml_opt.gpu_helper')


class GPUHelper:
    def __init__(self):
        self.use_cupy = False
        self.use_torch = False
        try:
            import cupy as cp
            self.cp = cp
            # quick smoke test
            _ = cp.arange(2)
            self.use_cupy = True
            logger.info('GPUHelper: CuPy available')
        except Exception:
            self.cp = None
            logger.info('GPUHelper: CuPy not available')
        try:
            import torch
            self.torch = torch
            self.use_torch = True
            logger.info('GPUHelper: PyTorch available')
        except Exception:
            self.torch = None
            logger.info('GPUHelper: PyTorch not available')

    def array(self, x):
        if self.use_cupy:
            return self.cp.asarray(x)
        return x

    def asnumpy(self, x):
        if self.use_cupy:
            return self.cp.asnumpy(x)
        return x

    def to_cupy(self, x):
        if not self.use_cupy:
            raise RuntimeError('CuPy not available')
        return self.cp.asarray(x)

    def searchsorted(self, arr, vals, side='left'):
        if self.use_cupy:
            return self.cp.searchsorted(arr, vals, side=side)
        import numpy as np
        return np.searchsorted(arr, vals, side=side)

    def memory_info(self):
        if self.use_cupy:
            try:
                free, total = self.cp.cuda.runtime.memGetInfo()
                return {'free': int(free), 'total': int(total)}
            except Exception as e:
                logger.warning('Unable to get GPU memory info: %s', e)
                return None
        return None


# single global helper
gpu_helper = GPUHelper()

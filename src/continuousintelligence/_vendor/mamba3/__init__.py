"""Mamba-3 forward kernels from state-spaces/mamba, revision
 a14b1dff0454a3bc27d9eb31355dc01e4b2490ec (Apache-2.0; see LICENSE).

Includes fixed-length MIMO forward inference and the CuTe decode kernel.
Imports are relative. Dynamic symbols are cached locally for TileLang 0.1.8.
The decode kernel uses the optional cuda-streaming dependencies.
"""

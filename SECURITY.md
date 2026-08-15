# Security policy

HiCo-GS is research software that processes local datasets and model files. It
is not designed as a network-facing service. Avoid loading checkpoints, PLY
files, NumPy arrays, or other serialized artifacts from untrusted sources;
PyTorch and Python serialization formats may execute code while loading.

Please report a suspected vulnerability privately to
`crabwq@mail.nwpu.edu.cn`. Include the affected revision, impact, reproduction
steps, and any suggested mitigation. Do not include sensitive datasets or
credentials. We will acknowledge actionable reports and coordinate disclosure
when practical, but cannot promise production-style support timelines.

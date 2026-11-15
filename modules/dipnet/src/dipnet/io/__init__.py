"""dipnet.io: loading real data in, and nothing else.

* :mod:`dipnet.io.registry` - what datasets exist, from ``configs/data.yaml``
* :mod:`dipnet.io.download` - fetch and verify them
* :mod:`dipnet.io.manifest` - generate ``data/MANIFEST.md`` from the registry
* :mod:`dipnet.io.las` - a focused reader for the LAS pick logs
* :mod:`dipnet.io.picks` - expert picks for 16A and 16B, in one typed table
"""

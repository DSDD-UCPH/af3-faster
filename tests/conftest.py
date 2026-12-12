"""Shared test setup.

tokamax reads absl flags when a kernel is first configured and parses ``sys.argv`` if nobody did; under pytest that is pytest's own
command line (``-q``, ``-p ...``), which absl rejects. alphafold3-colabfold >= 3.1.15 reaches tokamax's GLU from the diffusion transformer,
so mark the flags parsed with their defaults, as an absl ``app.run`` would have.
"""
try:
    from absl import flags

    if not flags.FLAGS.is_parsed():
        flags.FLAGS.mark_as_parsed()
except ImportError:
    pass

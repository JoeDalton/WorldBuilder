"""
Every noise the features draw from, on the CPU (pure numpy; the GPU twins
are ``shaders/hash_noise.glsl`` and ``shaders/noise_*.glsl``):

- :mod:`~world_builder.noise.hashing`: the hashes (pcg3d, the 64-bit lattice
  hash, the swell's).
- :mod:`~world_builder.noise.value`: lattice value noise (3-D pcg, the
  forest's 2-D, the swell's).
- :mod:`~world_builder.noise.simplex`: 3-D simplex fbm, ridged and warp (the
  terrain, the asteroids, the stars, the weather).
- :mod:`~world_builder.noise.volumes`: tileable 3-D volumes drawn from
  textures (the clouds' value, curl and Worley noise; the magma's) and their
  CPU samplers.
- :mod:`~world_builder.noise.native`: the native library (``libwb_noise``)
  that sums the octaves, and runs the terrain's, the swell's and the
  scatter's loops, in C.
"""

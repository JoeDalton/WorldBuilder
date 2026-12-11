"""
Every noise the features draw from, on the CPU (pure numpy; the GPU twins
are ``shaders/hash_noise.glsl`` and ``shaders/noise_*.glsl``):

- :mod:`~world_builder.noise.hashing`: the hashes (pcg3d, the 64-bit lattice
  hash, the scatter's cell hash, the lightning's key hash, the shaders' float
  hash, the swell's).
- :mod:`~world_builder.noise.value`: lattice value noise (3-D pcg, also read
  in 2-D by the forest; the swell's).
- :mod:`~world_builder.noise.perlin`: the bolts' 1-D gradient noise.
- :mod:`~world_builder.noise.spectral`: 1/f images and blue noise.
- :mod:`~world_builder.noise.simplex`: 3-D simplex fbm, ridged and warp (the
  terrain, the asteroids, the stars, the weather).
- :mod:`~world_builder.noise.volumes`: tileable 3-D volumes drawn from
  textures (the clouds' value, curl and Worley noise; the magma's) and their
  CPU samplers.
- :mod:`~world_builder.noise.native`: the native library (``libwb_noise``)
  that sums the octaves, and runs the terrain's, the swell's and the
  scatter's loops, in C.

Kept apart on purpose (each looks like another; merging them would change
what is drawn, or break a twin):

- **Simplex** (:mod:`.simplex`) **vs value noise** (:mod:`.value`): different
  noises, not two copies. Simplex has no axis-aligned grain and stays cheap
  in octaves over millions of cells (the terrain, the stars); value noise is
  blobby, which the sun's cells and the magma want. Swapping one for the
  other redesigns every landform.
- **The 64-bit** :func:`~.hashing.lattice_hash` **vs**
  :func:`~.hashing.cell_hash`: the lattice hash xors products, so cells
  (-1, 1, 0) and (1, -1, 0) collide; fine under a noise's blend, but a scatter
  would repeat whole cells of rocks. Each is also bit-twinned in C
  (``noise.c``, ``scatter.c``).
- **The swell** (:func:`~.hashing.swell_lattice`, :func:`~.value.swell_noise`,
  ``noise_swell.glsl``, ``terrain/native/swell.h``): three copies of one
  noise that must agree bit for bit (the drawn water and the CPU's floating
  and collisions). Its own 32-bit hash could be pcg3d, but only by changing
  all three at once (and writing pcg3d in C), rebuilding the native library
  and raising its ABI. Considered and dropped as a hassle for one hash
  saved (see :func:`~.hashing.swell_lattice`).
- **The clouds' volume** (:func:`~.volumes.value_noise_volume`): a 64^3
  texture from a 16^3 ``rng`` grid, smoothstep-blended and stretched to
  [0, 1] for its 8-bit upload, not :func:`~.value.value_noise` (pcg, quintic,
  unnormalised). Its numbers are every cloud's shape and the calibrations
  measured on it; the native ``wb_volume_fbm`` and
  ``clouds.noise.volume_fbm`` read it. The merge was considered and
  dropped as a hassle for one function saved (tiling, re-normalising,
  re-checking every cloud, re-deriving its golden values).
- **Integer pcg3d** (``hash_noise.glsl``) **vs the float hash**
  (``hash_float.glsl``): pcg3d is exact at any cell and twinned in numpy;
  the float hash loses its fraction past about 1e4 and is kept for the
  textures nothing on the CPU reads (the sea's, the shimmer's) and the
  bolts' 1-D gradients.
- **Single copies**: Worley and curl (:mod:`.volumes`), the 1-D Perlin
  (:mod:`.perlin`), the spectral images (:mod:`.spectral`) have no near
  twin to merge with.
"""

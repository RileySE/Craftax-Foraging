# Vendored upstream Craftax (for `--task craftax`)

This directory is the Craftax game from upstream Craftax, used by
`forageworld/ppo_rnn.py --task craftax` as a control for Forageworld. Only
the import paths have been changed, so the game itself (world generation,
dynamics, reward, termination and observations) is exactly upstream's. The
code that fits it to the training harness is in `forageworld/craftax_task.py`.

- Source: https://github.com/MichaelTMatthews/Craftax, tag `v1.7.0`
  (commit `d8499d3da008f21c8b67404aae72551c9b1d636a`).
- Copied: `craftax/__init__.py`, `craftax/craftax/` (minus
  `play_craftax.py` and `glyph_renderer.py`, which training does not use) and
  `craftax/environment_base/`. The texture PNGs in `craftax/assets/` are
  unchanged. The texture cache that upstream writes there on first render
  (`texture_cache.pbz2`) is git-ignored.
- Changed: import paths only. Every `from craftax.craftax.` became
  `from forageworld.craftax_upstream.craftax.` and every
  `from craftax.environment_base` became
  `from forageworld.craftax_upstream.environment_base`. To check against a
  clone of upstream at `v1.7.0`:

  ```
  diff -r -x assets -x play_craftax.py -x glyph_renderer.py -x __pycache__ <clone>/craftax/craftax craftax
  diff -r -x __pycache__ <clone>/craftax/environment_base environment_base
  ```

  The only differences reported should be those import lines.
- License: MIT, see `CRAFTAX_LICENSE` at the repository root.

## Differences from the Craftax that Forageworld forked

Forageworld was forked from upstream commit `9ad9965` (2024-03-28, just after
v1.2.0). From there to v1.7.0, these upstream changes alter the Craftax game:

1. **Climbing up a ladder** (v1.4.0, upstream calls it a bug fix). At the fork,
   `ASCEND` worked only after killing 8 monsters on the current floor, the same
   requirement as `DESCEND`. Now standing on the up ladder is enough.
2. **Plant growth** (v1.5.0, listed in upstream's errata). At the fork, every
   `DO` aimed at an in-bounds block that is not a growing plant reset the age of
   plant slot 0, so the first sapling planted could hardly ever ripen. Now
   only eating a plant resets an age, and only that plant's.
3. **Mobs in the symbolic observation** (v1.7.0, listed in upstream's errata).
   At the fork, each mob slot wrote its visibility into the mob channels with
   `.set`, so a dead slot, or an off-screen mob above or to the left of the
   view, could overwrite a visible mob of the same class and type with 0. The
   off-screen case happened because JAX wraps negative indices into the view.
   Now each slot writes with `.max`, so only visible mobs are drawn and
   nothing is erased. Forageworld's own renderer
   (`forageworld/craftax/renderer.py`) deliberately keeps the fork's behaviour.

4. **World generation** (v1.4.0, the `always_diamond` option, off by default).
   Even when off, the option draws an extra random number on every floor
   that is generated from noise, and on a floor with no stone (the boss
   floor) it writes stone into a cell anyway. For the same key, floors 0-7
   have the same terrain as at the fork, but ladders on the noise-generated
   floors (0, 2 and 5-8) are placed with different draws, from the same
   distribution. The boss floor's corner cell (0, 0), which is walled in,
   is stone instead of wall.

Chest loot also no longer makes two unused random draws. That changes which
loot a given key gives, but not its distribution.

These do not change the game: the environment base classes no longer depend
on gymnax, the env is split into `CraftaxSymbolicEnv` (auto-reset) and
`CraftaxSymbolicEnvNoAutoReset` (used here), `info` no longer carries the
score (`craftax_task.py` adds it back), the declared observation dtype is
float32, textures load lazily, and the pixel observation (not used here) is
10 rather than 7 pixels per block.

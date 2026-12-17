"""The original Craftax task (--task craftax) for the training harness in
ppo_rnn.py.

The game itself is upstream Craftax, vendored in forageworld/craftax_upstream
with nothing changed but its import paths (see UPSTREAM.md there). This module
adapts it to the harness's interface without touching its dynamics:

* CraftaxTaskState is upstream's EnvState plus the three per-episode fields
  the harness reads from a Forageworld state: env_id (logged as episode_id),
  map_seed (logged with every step, and replayable with --replay_map_seed) and
  player_starting_position (the origin of the auxiliary displacement target).
  Upstream's game logic only ever updates a state with .replace() or a
  tree_map over two states, both of which keep the subclass and carry the
  extra fields through untouched, so the Craftax fields evolve exactly as they
  do upstream.

* CraftaxTaskSymbolicEnv is upstream's CraftaxSymbolicEnvNoAutoReset (resets
  are done by the harness's wrappers, as for Forageworld) with two additions.
  Each episode's world is generated from an integer map seed drawn from the
  reset key, the same way Forageworld's generate_world does it, so that a
  logged map_seed regenerates its world. Upstream's world generator is run
  unchanged on a key made from that seed, so the distribution of worlds is
  Craftax's. And the step adds the keys the harness's logging reads from
  Forageworld's info to upstream's: the Craftax score (the geometric mean of
  the achievement success rates with a 1% offset, as Craftax reports it) and
  the number of live melee and ranged mobs on the player's floor.
"""

import dataclasses
from typing import Optional

import jax
import jax.numpy as jnp
from flax import struct

from forageworld.craftax.constants import OBS_DIM as FORAGEWORLD_OBS_DIM
from forageworld.craftax.world_gen.world_gen import MAP_SEED_BOUND
from forageworld.craftax_upstream.craftax.constants import BLOCK_PIXEL_SIZE_IMG, OBS_DIM
from forageworld.craftax_upstream.craftax.craftax_state import EnvState
from forageworld.craftax_upstream.craftax.envs.craftax_symbolic_env import (
    CraftaxSymbolicEnvNoAutoReset,
)

# EpisodeInfoWrapper decides whether a mob is on screen from Forageworld's
# OBS_DIM; the two games have the same view, so that is right for both.
assert tuple(OBS_DIM) == tuple(FORAGEWORLD_OBS_DIM)


@struct.dataclass
class CraftaxTaskState(EnvState):
    # Defaults only because EnvState's last field has one; reset_env always
    # sets all three.
    env_id: jnp.ndarray = None
    map_seed: jnp.ndarray = None
    player_starting_position: jnp.ndarray = None


class CraftaxTaskSymbolicEnv(CraftaxSymbolicEnvNoAutoReset):
    def __init__(self, replay_map_seed: Optional[int] = None):
        # Craftax's own static params: the 48 x 48, 9-floor game.
        super().__init__()
        # When set, every reset regenerates the world of this map seed instead
        # of drawing a new one (--replay_map_seed).
        self.replay_map_seed = replay_map_seed

    def reset_env(self, rng, params):
        # As in Forageworld's generate_world: the map seed and the episode id
        # come from separate halves of the key, so that replayed episodes
        # still get distinct ids.
        seed_rng, env_id_rng = jax.random.split(rng)
        if self.replay_map_seed is None:
            map_seed = jax.random.randint(
                seed_rng, (), 0, MAP_SEED_BOUND, dtype=jnp.int32
            )
        else:
            map_seed = jnp.asarray(self.replay_map_seed, dtype=jnp.int32)
        obs, state = super().reset_env(jax.random.PRNGKey(map_seed), params)
        state = CraftaxTaskState(
            **{field.name: getattr(state, field.name) for field in dataclasses.fields(state)},
            env_id=jax.random.randint(env_id_rng, shape=(1,), minval=0, maxval=999999),
            map_seed=map_seed,
            player_starting_position=state.player_position,
        )
        return obs, state

    def step_env(self, rng, state, action, params):
        obs, state, reward, done, info = super().step_env(rng, state, action, params)
        # info already holds the achievements, as upstream logs them
        # (success rate in percent, on the episode's final step).
        achievements = state.achievements * done * 100.0
        info["score"] = jnp.exp(jnp.mean(jnp.log(1 + achievements))) - 1.0
        info["num_melee_mobs"] = state.melee_mobs.mask[state.player_level].sum()
        info["num_ranged_mobs"] = state.ranged_mobs.mask[state.player_level].sum()
        return obs, state, reward, done, info


def make_video_frame_renderer():
    """A frame renderer for FastVideoWrapper, which calls it as
    render(state, block_pixel_size): upstream's pixel renderer at the video
    resolution. Builds (or loads) upstream's texture cache, so only call it
    when videos are on."""
    from forageworld.craftax_upstream.craftax.renderer import make_craftax_pixel_renderer

    render = make_craftax_pixel_renderer(BLOCK_PIXEL_SIZE_IMG)

    def render_frame(state, block_pixel_size):
        assert block_pixel_size == BLOCK_PIXEL_SIZE_IMG, (
            "Craftax video frames are rendered at BLOCK_PIXEL_SIZE_IMG"
        )
        return render(state)

    return render_frame

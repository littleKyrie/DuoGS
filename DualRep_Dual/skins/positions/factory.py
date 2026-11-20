# Construct only the selected position strategy, including checkpoint restoration.

def create_position(strategy_id, sequence, skin_config, memory_config, seeds=None, construction=None):
    # Intentionally no global registry or eager imports of optional strategies.
    if strategy_id == "local_anchor":
        from .local_anchor.model import LocalAnchor

        # Restore saved seed construction state or use newly initialized seeds.
        if construction is not None:
            from DualRep_Dual.core.types import SkinSeeds
            seeds = SkinSeeds(**construction["seeds"])
        if seeds is None:
            raise ValueError("Position construction requires seed state")
        return LocalAnchor(sequence, seeds, skin_config, memory_config)
    raise ValueError("Unknown or removed position strategy: " + str(strategy_id))

"""Replay source-bound substitutions with an explicit placement policy."""
from allocation_lifetime_replay_5155 import Timeline
from reservation_scenarios_5348 import forecast_scenarios
from workspace_placement_policies_5364 import replay


def forecast_high_end(model, replacements, holds, scenarios):
    original = Timeline.replay
    try:
        Timeline.replay = lambda timeline, ends: replay(timeline, ends, 'BEST_FIT_HIGH')
        return forecast_scenarios(model, replacements, holds, scenarios)
    finally:
        Timeline.replay = original

from __future__ import annotations

import json

try:
    from .action_space import parse_action
except Exception:
    from action_space import parse_action


def score_completion(completion: str, reward_table_text: str) -> float:
    action = parse_action(completion)
    if action is None:
        return 0.0
    try:
        table = json.loads(reward_table_text)
    except Exception:
        return 0.0
    return float(table.get(action.key(), 0.0))


try:
    from swift.rewards import ORM, orms

    class CompressionReward(ORM):
        def __call__(self, completions, reward_table, **kwargs):
            return [score_completion(text, table) for text, table in zip(completions, reward_table)]

    orms["codeshrink_acc"] = CompressionReward
except Exception:
    pass

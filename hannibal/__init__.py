"""Hannibal, a StarCraft II Zerg bot that learns to play from scratch with PPO.

    scaffold.py    the game interface: observations, the action space and its legality
                   mask, carrying out actions, shaped rewards and game metrics
    agent.py       StarAgent: the policy network and its PPO training, on top of Scaffold
    networks.py    the network modules: map and entity encoders, MLP, policy heads
    rollout.py     the rollout buffer and return normalization PPO trains with
    curriculum.py  training stages, opponent sampling and prioritized self-play
    evaluation.py  performance scores, radar charts and Elo for finished games
"""

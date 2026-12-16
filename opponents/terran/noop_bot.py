"""The opponent of the first curriculum stage: a Terran bot that never builds or fights."""

from sc2.bot_ai import BotAI


class NoopBot(BotAI):
    async def on_step(self, iteration: int):
        pass

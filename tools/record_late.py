"""Record the teacher games described in tools/record_late.toml."""
import asyncio
from pathlib import Path

from pretrain import load_config, record

if __name__ == "__main__":
    asyncio.run(record(load_config(Path(__file__).with_suffix(".toml"))))

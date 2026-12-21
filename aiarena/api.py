"""Local AI Arena ladder queries and replay downloads."""

import argparse
import getpass
import json
import os
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import requests

BASE_URL = "https://aiarena.net/api/"
TOKEN_FILE = Path.home() / ".config" / "starrl" / "aiarena.token"
TIMEOUT = (10, 60)


def configure():
    token = getpass.getpass("AI Arena API token: ").strip()
    if not token:
        raise ValueError("No token entered.")
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(os.open(TOKEN_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
        os.fchmod(file.fileno(), 0o600)
        file.write(token + "\n")
    print(f"Token saved to {TOKEN_FILE}")


def load_token():
    token = os.environ.get("AIARENA_API_TOKEN", "").strip()
    if not token and TOKEN_FILE.is_file():
        token = TOKEN_FILE.read_text().strip()
    if not token:
        raise ValueError("Run python -m aiarena.api configure to enter your token.")
    return token


class ArenaAPI:
    def __init__(self, token):
        self.headers = {"Authorization": f"Token {token}", "Accept": "application/json"}

    def get(self, path, params=None):
        url = urljoin(BASE_URL, path)
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc != "aiarena.net" or not parsed.path.startswith("/api/"):
            raise ValueError("API requests must stay on https://aiarena.net/api/.")
        with requests.get(url, headers=self.headers, params=params, timeout=TIMEOUT, allow_redirects=False) as response:
            if response.status_code != 200:
                raise ValueError(f"AI Arena returned HTTP {response.status_code} for {parsed.path}.")
            return response.json()

    def list(self, path, limit, params=None):
        records = []
        while path and len(records) < limit:
            page = self.get(path, params)
            records.extend(page["results"][:limit - len(records)])
            path = page.get("next")
            params = None
        return records

    def matches(self, bot_id, limit):
        return self.list("match-participations/", limit, {"bot": bot_id, "ordering": "-match"})

    def current_user(self):
        user = self.get("auth/").get("current_user")
        if not user:
            raise ValueError("AI Arena did not authenticate your account.")
        return user

    def my_bots(self):
        user = self.current_user()
        bots = self.list("bots/", 100, {"user": user["id"]})
        return [
            {
                "id": bot["id"],
                "name": bot["name"],
                "competitions": self.list("competition-participations/", 100, {"bot": bot["id"]}),
            }
            for bot in bots
        ]

    def download_replays(self, bot_id, limit, directory):
        directory.mkdir(parents=True, exist_ok=True)
        for participation in self.matches(bot_id, limit):
            match_id = int(participation["match"])
            target = directory / f"{match_id}.SC2Replay"
            if target.exists():
                continue
            results = self.list("results/", 1, {"match": match_id})
            url = results[0].get("replay_file") if results else None
            if not url or url == "null":
                continue
            temporary = target.with_suffix(".part")
            try:
                # Replay URLs may point to signed external storage. Use no API auth.
                with requests.get(url, stream=True, timeout=TIMEOUT) as response:
                    if response.status_code != 200:
                        raise ValueError(f"Replay {match_id} returned HTTP {response.status_code}.")
                    with temporary.open("wb") as file:
                        for chunk in response.iter_content(chunk_size=65536):
                            file.write(chunk)
                temporary.replace(target)
                print(target)
            finally:
                temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("configure", help="privately enter and save your API token")
    commands.add_parser("check", help="check API access")
    commands.add_parser("my-bots", help="show your bots and competition standings")
    query = commands.add_parser("get", help="query any documented API path")
    query.add_argument("path", help="e.g. bots/?search=StarRL")
    matches = commands.add_parser("matches", help="list a bot's recent match participations")
    matches.add_argument("bot_id", type=int)
    matches.add_argument("--limit", type=int, default=20)
    replays = commands.add_parser("replays", help="download a bot's recent match replays")
    replays.add_argument("bot_id", type=int)
    replays.add_argument("--limit", type=int, default=10)
    replays.add_argument("--directory", type=Path, default=Path("data/aiarena/replays"))
    args = parser.parse_args()
    if getattr(args, "limit", 1) < 1:
        parser.error("--limit must be positive")
    try:
        if args.command == "configure":
            configure()
            return
        api = ArenaAPI(load_token())
        if args.command == "check":
            print(json.dumps(api.current_user(), indent=2))
        elif args.command == "my-bots":
            print(json.dumps(api.my_bots(), indent=2))
        elif args.command == "get":
            print(json.dumps(api.get(args.path), indent=2))
        elif args.command == "matches":
            print(json.dumps(api.matches(args.bot_id, args.limit), indent=2))
        else:
            api.download_replays(args.bot_id, args.limit, args.directory / str(args.bot_id))
    except requests.RequestException:
        parser.exit(1, "AI Arena request failed. Check connectivity and retry.\n")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()

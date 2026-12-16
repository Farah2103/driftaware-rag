"""Read stored interactions locally."""
import argparse
import json
from src.config import get_settings
from src.storage.database import create_database
from src.storage.repositories import Repository

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--campaign-id")
    parser.add_argument("--week", type=int)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()
    repo = Repository(create_database(get_settings().database_url))
    print(json.dumps(repo.list_interactions(campaign_id=args.campaign_id, week=args.week,
                                           limit=args.limit), ensure_ascii=False, indent=2))

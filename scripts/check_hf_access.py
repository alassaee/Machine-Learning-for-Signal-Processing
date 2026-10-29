import sys

from dotenv import load_dotenv
from huggingface_hub import auth_check, whoami
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

from cosynth.config import load_config


def main() -> int:
    load_dotenv()
    print(f"Hugging Face user: {whoami()['name']}")
    blocked = 0
    for key, repo_id in load_config().models.items():
        try:
            auth_check(repo_id)
            status = "ok"
        except GatedRepoError:
            status = f"gated, request access at https://huggingface.co/{repo_id}"
            blocked += 1
        except RepositoryNotFoundError:
            status = "not found"
            blocked += 1
        print(f"{key:<12} {repo_id:<42} {status}")
    return 1 if blocked else 0


if __name__ == "__main__":
    sys.exit(main())

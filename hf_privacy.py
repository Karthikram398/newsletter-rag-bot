"""Prevent newsletter content uploads to unverified or public datasets."""


def require_private_dataset(api, repo_id):
    """Fail closed; create_repo(exist_ok=True) does not change existing visibility."""
    info = api.repo_info(repo_id=repo_id, repo_type="dataset")
    if getattr(info, "private", None) is not True:
        raise ValueError("Upload blocked: the destination dataset must be verified private")

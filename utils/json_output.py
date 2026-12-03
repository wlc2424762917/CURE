import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_json_atomic(path, payload):
    """Publish a complete JSON checkpoint so readers can safely resume."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=destination.parent, delete=False,
    ) as temporary:
        try:
            json.dump(payload, temporary, ensure_ascii=False, indent=2)
            temporary.close()
            os.replace(temporary.name, destination)
        finally:
            Path(temporary.name).unlink(missing_ok=True)

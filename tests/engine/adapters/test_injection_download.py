from pathlib import Path
from typing import Any

import pytest

from doctrace.engine.adapters.huggingface import download
from doctrace.engine.settings import EngineSettings


def test_downloads_pinned_allow_listed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    monkeypatch.setattr(
        download, "snapshot_download", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    settings = EngineSettings(_env_file=None, models_dir=tmp_path)

    download.download_injection_classifier(settings)

    ((args, kwargs),) = calls
    assert args == ("protectai/deberta-v3-base-prompt-injection-v2",)
    assert kwargs["revision"] == "90c9989b1a342275dd0d1a95aad283c04e075671"
    assert kwargs["local_dir"] == settings.injection_model_dir
    assert sorted(kwargs["allow_patterns"]) == sorted(
        [
            "config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
        ]
    )

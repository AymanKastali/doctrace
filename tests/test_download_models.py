from unittest.mock import Mock, create_autospec

import pytest

from doctrace import download_models
from doctrace.settings import Settings


@pytest.fixture
def downloads(monkeypatch):
    """Replace the three downloaders; autospec still rejects a call their real signature would."""
    recorder = Mock()
    for name, owner, attribute in [
        ("ollama", download_models.ollama.Client, "pull"),
        ("docling", download_models.model_downloader, "download_models"),
        ("hugging_face", download_models, "snapshot_download"),
    ]:
        fake = create_autospec(getattr(owner, attribute))
        recorder.attach_mock(fake, name)
        monkeypatch.setattr(owner, attribute, fake)
    return recorder


def test_downloads_every_model_into_the_directory_the_app_loads_it_from(downloads):
    settings = Settings()

    download_models.main()

    pulled_models = [call.args[-1] for call in downloads.ollama.call_args_list]
    assert pulled_models == [settings.llm_model, settings.embedding_model]
    assert downloads.docling.call_args.kwargs["output_dir"] == settings.docling_models_dir
    assert {call.kwargs["local_dir"] for call in downloads.hugging_face.call_args_list} == {
        settings.tokenizer_dir,
        settings.injection_classifier_dir,
        settings.reranker_dir,
    }


def test_stopped_ollama_fails_before_the_other_downloads_start(downloads):
    downloads.ollama.side_effect = ConnectionError

    with pytest.raises(ConnectionError):
        download_models.main()

    downloads.docling.assert_not_called()
    downloads.hugging_face.assert_not_called()

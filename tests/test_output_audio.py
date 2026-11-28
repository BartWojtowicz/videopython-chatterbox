from unittest.mock import Mock

import numpy as np
import pytest
import torch

from chatterbox import ChatterboxMultilingualTTS, ChatterboxTTS, ChatterboxVC
from chatterbox.tts_turbo import ChatterboxTurboTTS


@pytest.fixture
def vocoder():
    waveform = torch.tensor([[0.125, -0.5, 0.25]], dtype=torch.float16)
    return Mock(inference=Mock(return_value=(waveform, None)))


def check_output(model, output, vocoder):
    waveform, _ = vocoder.inference.return_value
    assert model.sr == 24000
    assert output.device.type == "cpu"
    assert not output.requires_grad
    torch.testing.assert_close(output, waveform.float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("model_type", "kwargs"),
    [
        (ChatterboxTTS, {}),
        (ChatterboxMultilingualTTS, {"language_id": "en"}),
        (ChatterboxTurboTTS, {}),
    ],
)
def test_synthesis_returns_vocoder_samples(model_type, kwargs, vocoder):
    tokens = torch.tensor([[1, 2]])
    tokenizer = Mock(return_value=Mock(input_ids=tokens))
    tokenizer.text_to_tokens.return_value = tokens
    t3 = Mock(hp=Mock(start_text_token=3, stop_text_token=4))
    t3.inference.return_value = tokens
    t3.inference_turbo.return_value = tokens[0]
    conds = Mock(t3=Mock(emotion_adv=torch.tensor([[[0.5]]])))
    model = model_type(
        t3=t3, s3gen=vocoder, ve=None, tokenizer=tokenizer, device="cpu", conds=conds
    )

    check_output(model, model.generate("Hello.", **kwargs), vocoder)


def test_voice_conversion_returns_vocoder_samples(monkeypatch, vocoder):
    monkeypatch.setattr(
        "chatterbox.vc.librosa.load",
        lambda path, sr: (np.zeros(1600, dtype=np.float32), sr),
    )
    vocoder.tokenizer.return_value = (torch.tensor([[1, 2]]), None)
    model = ChatterboxVC(vocoder, device="cpu", ref_dict={})

    check_output(model, model.generate("voice.wav"), vocoder)

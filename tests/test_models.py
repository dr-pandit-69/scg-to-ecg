import torch

from scg_to_ecg.models import (
    DifferentiableSpectrogram,
    FrequencyDiscriminator,
    TimeDiscriminator,
    TransformerGenerator,
)


def test_model_shapes_and_backward() -> None:
    sequence_length = 1000
    generator = TransformerGenerator(
        sequence_length,
        d_model=32,
        nhead=4,
        num_layers=1,
        dropout=0.0,
    )
    state_keys = set(generator.state_dict())
    assert "enc.0.weight" in state_keys
    assert "pos.pe" in state_keys
    assert "dec.3.weight" in state_keys
    scg = torch.randn(2, 1, sequence_length, requires_grad=True)
    generated = generator(scg)
    assert generated.shape == (2, 1, sequence_length)

    time_discriminator = TimeDiscriminator(sequence_length, base=8)
    assert time_discriminator(generated).shape == (2, 1)

    spectrogram = DifferentiableSpectrogram(n_fft=256, hop_length=128)
    frequency_bins, time_bins = spectrogram.output_shape(sequence_length)
    spectrum = spectrogram(generated[:, 0, :])
    assert spectrum.shape == (2, 1, frequency_bins, time_bins)

    frequency_discriminator = FrequencyDiscriminator(
        frequency_bins,
        time_bins,
        base=4,
    )
    loss = frequency_discriminator(spectrum).mean() + generated.abs().mean()
    loss.backward()
    assert scg.grad is not None

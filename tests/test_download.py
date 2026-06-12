from scg_to_ecg.download import parse_checksums


def test_checksum_parser() -> None:
    parsed = parse_checksums(
        "abc123 file.dat\n"
        "def456 *file.hea\n"
        "\n"
    )
    assert parsed == {"file.dat": "abc123", "file.hea": "def456"}

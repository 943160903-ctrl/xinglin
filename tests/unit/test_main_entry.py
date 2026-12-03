from main import parse_args


def test_main_defaults_to_local_server() -> None:
    args = parse_args([])

    assert args.host == "127.0.0.1"
    assert args.port == 8000
    assert args.reload is False
    assert args.log_level == "info"


def test_main_accepts_server_options() -> None:
    args = parse_args(["--host", "0.0.0.0", "--port", "8080", "--reload"])

    assert args.host == "0.0.0.0"
    assert args.port == 8080
    assert args.reload is True

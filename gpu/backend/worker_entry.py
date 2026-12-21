"""Thin launcher so Windows decode children never import the API or Torch."""

if __name__ == "__main__":
    import multiprocessing
    import sys

    multiprocessing.freeze_support()
    if sys.argv[1:2] == ["--native-storage"]:
        from core.native_storage import cli

        raise SystemExit(cli(sys.argv[2:]))
    elif sys.argv[1:] == ["--mcp"]:
        from soundbot_mcp import create_server

        create_server().run(transport="stdio")
    elif sys.argv[1:] == ["--native-gpu"]:
        import main
        from native_gpu import run

        run(main)
    else:
        raise SystemExit("Expected --native-gpu, --native-storage or --mcp")

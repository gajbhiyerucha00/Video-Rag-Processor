"""python -m video_agent [--host 127.0.0.1] [--port 8000] [--config config.json]"""
import argparse
import sys


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="video_agent", description="Phase 8 Video-RAG agent API")
    p.add_argument("--config", help="JSON settings file (or set VIDEO_AGENT_CONFIG)")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.add_argument("--rag-backend", choices=["auto", "phase7", "mock"], help="override phase7.backend")
    args = p.parse_args(argv)
    try:
        import uvicorn
        from .api.app import create_app
        from .config import AgentSettings
        from .exceptions import ConfigurationError
    except ImportError as exc:
        print(f"Missing dependency: {exc}. Install with: pip install fastapi \"uvicorn[standard]\" python-multipart",
              file=sys.stderr)
        return 2
    try:
        settings = AgentSettings.load(args.config)
        if args.rag_backend:
            settings.phase7.backend = args.rag_backend
        settings.validate()
    except ConfigurationError as exc:
        print(f"Configuration error: {exc.message}", file=sys.stderr)
        return 2
    uvicorn.run(create_app(settings), host=args.host or settings.server.host, port=args.port or settings.server.port,
                log_level=settings.server.log_level.lower())
    return 0


if __name__ == "__main__":
    sys.exit(main())
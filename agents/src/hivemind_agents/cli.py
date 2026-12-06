"""hm-agents: run the chat service (with the relay and the sweep), carry the business's events once, make signing
keys, check the model names."""

import argparse
import secrets
import sys


def build_service():
    import httpx

    from hivemind_agents import settings, tracing
    from hivemind_agents.backend_client import CALL_S
    from hivemind_agents.capabilities.identity import IdentityVerifier
    from hivemind_agents.chat import ChatService, Deps
    from hivemind_agents.llm import ModelRouter
    from hivemind_agents.store import ChatStore
    from hivemind_agents.ticket_graph import TicketContext, Tickets, checkpoint_pool

    endpoint = settings.traces_endpoint()
    tracer = tracing.Tracer(tracing.make_provider(tracing.otlp_exporter(endpoint) if endpoint else None))
    verifier = IdentityVerifier(settings.signing_key("HM_SESSION_SECRET"), settings.signing_key("HM_CASE_TOKEN_SECRET"))
    http = httpx.Client(base_url=settings.backend_url(), timeout=CALL_S)
    llm = ModelRouter(settings.load_models(), tracer)
    store = ChatStore(settings.agent_conninfo())
    tickets = Tickets(TicketContext(http=http, store=store, tracer=tracer, verifier=verifier, llm=llm),
                      checkpoint_pool(settings.agent_conninfo()))
    deps = Deps(http=http, llm=llm, store=store, tracer=tracer, verifier=verifier, tickets=tickets)
    return ChatService(deps)


def app():
    """for `uvicorn --factory hivemind_agents.cli:app`."""
    from hivemind_agents import settings
    from hivemind_agents.api import create_app
    from hivemind_agents.limits import Limits
    from hivemind_agents.panel import PanelReader
    from hivemind_agents.relay import Relay
    from hivemind_agents.sweep import Sweep

    service = build_service()
    return create_app(service, PanelReader(settings.agent_conninfo()), settings.panel_key(),
                      Relay(service.deps.tickets), Sweep(service), Limits(*settings.screen_limits()))


def new_keys() -> str:
    return (f"HM_SESSION_SECRET={secrets.token_urlsafe(48)}\n"
            f"HM_CASE_TOKEN_SECRET={secrets.token_urlsafe(48)}\n"
            f"HM_PANEL_KEY={secrets.token_urlsafe(48)}\n")


def check_models() -> int:
    """asks each provider which models the key can use, and says whether every name in models.toml is one."""
    from google import genai

    from hivemind_agents import settings

    models = settings.load_models()
    key = settings.env(models.key_envs["google"])
    client = genai.Client(api_key=key)
    available = {m.name.removeprefix("models/") for m in client.models.list()}
    missing = 0
    for job in models.jobs.values():
        ok = job.model in available
        missing += not ok
        print(f"{'ok     ' if ok else 'MISSING'} {job.name}: {job.model}")
    if missing:
        print(f"{missing} model name(s) are not offered to this key. the key can use: " + ", ".join(sorted(available)))
    return 1 if missing else 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="hm-agents")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the chat service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("new-keys", help="print new signing keys and a panel key to paste into .env")
    sub.add_parser("check-models", help="check the model names in models.toml against the provider (calls google)")
    sub.add_parser("relay", help="carry the business's events not carried yet, once (the service does it every 2 s)")
    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn

        uvicorn.run(app(), host=args.host, port=args.port)
    elif args.command == "new-keys":
        sys.stdout.write(new_keys())
    elif args.command == "check-models":
        sys.exit(check_models())
    elif args.command == "relay":
        from hivemind_agents.relay import Relay

        service = build_service()
        print(f"carried {Relay(service.deps.tickets).poll_once()} event(s)")
        service.deps.tickets.close()


if __name__ == "__main__":
    main()

"""hm-agents: run the chat service (with the relay and the sweep), carry the business's events once, make signing
keys, check the model names, fetch the guard's local models, erase a customer's chats."""

import argparse
import secrets
import sys


def load_pii_finder():
    """the guard's two local models, or none when HM_PII_MODELS is off. they must have been fetched."""
    from hivemind_agents import settings
    from hivemind_agents.capabilities import pii_finder

    if not settings.pii_models():
        return None
    print("loading the guard's two local models (about 25 s)", file=sys.stderr, flush=True)
    try:
        return pii_finder.load()
    except pii_finder.MissingModels:
        sys.exit("the guard's local models are not fetched: run `uv run hm-agents fetch-pii-models` (about 4 GB, "
                 "once), or set HM_PII_MODELS=off to hide private details by the patterns alone")


def build_service(finder: bool = True):
    """`finder`: load the guard's local models (the relay alone does not read messages)"""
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
    deps = Deps(http=http, llm=llm, store=store, tracer=tracer, verifier=verifier, tickets=tickets,
                finder=load_pii_finder() if finder else None)
    return ChatService(deps)


def app():
    """for `uvicorn --factory hivemind_agents.cli:app`."""
    from hivemind_agents import settings
    from hivemind_agents.api import create_app
    from hivemind_agents.limits import Limits
    from hivemind_agents.live_map import LiveMap
    from hivemind_agents.panel import PanelReader
    from hivemind_agents.relay import Relay
    from hivemind_agents.retention import Retention, traces_client
    from hivemind_agents.sweep import Sweep

    service = build_service()
    live = LiveMap()
    service.deps.tracer.provider.add_span_processor(live)
    retention = Retention(service.deps.store, service.deps.tickets, traces_client(settings.traces_endpoint()))
    return create_app(service, PanelReader(settings.agent_conninfo()), settings.panel_key(),
                      Relay(service.deps.tickets), Sweep(service, retention=retention),
                      Limits(*settings.screen_limits()), live)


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


def erase_customer(customer_id: str) -> int:
    """deletes the customer's chats, or none while a case of theirs is still being worked (then says which)."""
    from hivemind_agents import settings
    from hivemind_agents.capabilities import registry  # noqa: F401 - loads the capabilities before the ticket path
    from hivemind_agents.retention import Retention, traces_client
    from hivemind_agents.store import ChatStore
    from hivemind_agents.ticket_graph import TicketContext, Tickets, checkpoint_pool

    store = ChatStore(settings.agent_conninfo())
    tickets = Tickets(TicketContext(http=None, store=store, tracer=None, verifier=None, llm=None),
                      checkpoint_pool(settings.agent_conninfo()))
    try:
        erased = Retention(store, tickets, traces_client(settings.traces_endpoint())).erase_customer(customer_id)
    finally:
        tickets.close()
    if erased.busy:
        for conversation_id, cases in erased.busy.items():
            print(f"kept {conversation_id}: still being worked: {', '.join(cases)}")
        print("nothing deleted; try again once those cases are settled")
        return 1
    print(f"deleted {len(erased.deleted)} chat(s) of {customer_id}, with their traces")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="hm-agents")
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve", help="run the chat service")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("new-keys", help="print new signing keys and a panel key to paste into .env")
    sub.add_parser("check-models", help="check the model names in models.toml against the provider (calls google)")
    sub.add_parser("relay", help="carry the business's events not carried yet, once (the service does it every 2 s)")
    sub.add_parser("fetch-pii-models", help="download the guard's two local models, once (about 4 GB, from hugging "
                                            "face)")
    erase = sub.add_parser("erase-customer", help="delete every chat of a customer, and its traces, at once")
    erase.add_argument("customer_id")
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

        service = build_service(finder=False)
        print(f"carried {Relay(service.deps.tickets).poll_once()} event(s)")
        service.deps.tickets.close()
    elif args.command == "fetch-pii-models":
        from hivemind_agents.capabilities import pii_finder

        for path in pii_finder.fetch():
            print(f"fetched {path}")
    elif args.command == "erase-customer":
        sys.exit(erase_customer(args.customer_id))


if __name__ == "__main__":
    main()

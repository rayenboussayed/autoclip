"""FastAPI application factory, lifespan evictor, CORS and OpenTelemetry wiring."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .. import __version__
from .config import get_settings
from .progress import progress_manager
from .routers import api, view
from .state import registry

# How often the lifespan task removes expired jobs. A module constant so tests can shrink it.
EVICT_SECONDS = 60.0

# OpenTelemetry setup
try:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    settings = get_settings()
    provider = TracerProvider(resource=Resource.create({"service.name": "autoclip-server"}))
    # Export only when a collector is configured: the console exporter would print every span (and
    # fail noisily once the process closes its streams).
    if settings.otp_endpoint:
        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otp_endpoint)))
    trace.set_tracer_provider(provider)
    _OTEL_AVAILABLE = True
except Exception:
    _OTEL_AVAILABLE = False


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    settings = get_settings()
    loop = asyncio.get_running_loop()  # lifespan always runs inside the app's event loop
    progress_manager.bind_loop(loop)

    async def evictor() -> None:
        while True:
            await asyncio.sleep(EVICT_SECONDS)
            # A failing job folder must not kill the eviction loop.
            try:
                await asyncio.to_thread(registry.evict_expired, settings.job_ttl_seconds)
                api.prune_download_locks()
            except Exception as exc:
                import logging

                logging.getLogger("autoclip.server").warning("evictor pass failed: %s", exc)

    task = asyncio.ensure_future(evictor())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


def create_app() -> FastAPI:
    settings = get_settings()
    # docs leak the full API schema when the server is public; hide them unless auth is off or explicitly on loopback
    hidden = {"docs_url": None, "redoc_url": None, "openapi_url": None} if settings.auth_enabled else {}
    app = FastAPI(title="autoclip server", version=__version__, lifespan=lifespan, **hidden)  # type: ignore[arg-type]
    # Same-origin by default: no CORS headers at all unless the operator opts in with an explicit list
    allowed = [origin.strip() for origin in settings.cors_allow_origins.split(",") if origin.strip()]
    if allowed:
        if "*" in allowed:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=allowed,
                allow_credentials=False,  # wildcard + credentials is an attack, not a convenience
                allow_methods=["*"],
                allow_headers=["*"],
            )
        else:
            app.add_middleware(
                CORSMiddleware,
                allow_origins=allowed,
                allow_credentials=True,
                allow_methods=["*"],
                allow_headers=["*"],
            )
    app.include_router(api.router)
    app.include_router(view.router)

    if _OTEL_AVAILABLE:
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(app)
        except Exception:  # noqa: S110
            pass
    return app


app = create_app()


def main() -> int:
    import uvicorn

    settings = get_settings()
    uvicorn.run("autoclip.server.main:app", host=settings.host, port=settings.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

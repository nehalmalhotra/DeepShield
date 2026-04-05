from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from api.routers import auth, enrollment, verification, session
from api.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load ML models, connect DB
    print("DeepShield backend starting...")
    yield
    # Shutdown
    print("DeepShield backend shutting down...")


app = FastAPI(
    title="DeepShield API",
    description="Real-time deepfake detection for live video conferencing",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router, prefix="/api/auth", tags=["Authentication"])
app.include_router(enrollment.router, prefix="/api/enrollment", tags=["Enrollment"])
app.include_router(verification.router, prefix="/api/verify", tags=["Verification"])
app.include_router(session.router, prefix="/api/session", tags=["Session"])


@app.get("/health")
async def health_check():
    return {"status": "ok", "service": "DeepShield API"}

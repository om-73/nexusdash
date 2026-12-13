from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from .api.routers import data, eda, ml, db, agent, jobs
from .core import state

app = FastAPI(title="Data Engine API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Multi-tenant session isolation middleware (P4)
@app.middleware("http")
async def session_middleware(request: Request, call_next):
    session_id = request.headers.get("X-Session-ID") or request.query_params.get("session_id") or "default"
    token = state.current_session_id.set(session_id)
    try:
        response = await call_next(request)
        response.headers["X-Session-ID"] = session_id
        return response
    finally:
        state.current_session_id.reset(token)

# Register Routers
app.include_router(data.router, tags=["Data"])
app.include_router(eda.router, tags=["EDA"])
app.include_router(ml.router, tags=["ML"])
app.include_router(db.router, tags=["Database"])
app.include_router(agent.router, prefix="/agent", tags=["Agent"])
app.include_router(jobs.router, tags=["Async Jobs"])

@app.get("/")
@app.head("/")
def read_root():
    return {"message": "Data Engine v2 (Modular) is running"}

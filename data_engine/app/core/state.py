from typing import List, Optional, Dict, Any
import pandas as pd
import time
import threading
import contextvars

# ContextVar for request-level session isolation across async coroutines
current_session_id: contextvars.ContextVar[str] = contextvars.ContextVar("current_session_id", default="default")

class SessionState:
    def __init__(self, session_id: str = "default"):
        self.session_id: str = session_id
        self.active_df: Optional[pd.DataFrame] = None
        self.active_file_path: Optional[str] = None
        self.history_stack: List[pd.DataFrame] = []
        self.redo_stack: List[pd.DataFrame] = []
        self.action_history: List[str] = []
        self.redo_action_history: List[str] = []
        self.active_model = None
        self.active_model_metadata: Optional[dict] = None
        self.active_encoders: dict = {}
        self.last_accessed: float = time.time()

    def touch(self):
        self.last_accessed = time.time()

# Thread-safe Session Registry
_session_lock = threading.Lock()
_sessions: Dict[str, SessionState] = {}
_default_session = SessionState("default")
_sessions["default"] = _default_session

def get_session(session_id: Optional[str] = None) -> SessionState:
    global _sessions
    if not session_id:
        try:
            session_id = current_session_id.get()
        except Exception:
            session_id = "default"
    
    if not session_id or session_id.strip() == "":
        session_id = "default"

    with _session_lock:
        if session_id not in _sessions:
            # Memory safety: prune idle sessions inactive for > 2 hours
            if len(_sessions) > 40:
                now = time.time()
                expired = [k for k, s in _sessions.items() if k != "default" and (now - s.last_accessed > 7200)]
                for k in expired:
                    del _sessions[k]
            _sessions[session_id] = SessionState(session_id)
        
        session = _sessions[session_id]
        session.touch()
        return session

# Dynamic module-level proxies for backward-compatible attribute access
def __getattr__(name: str):
    session = get_session()
    if hasattr(session, name):
        return getattr(session, name)
    raise AttributeError(f"module 'state' has no attribute '{name}'")

# Accessors with optional session_id override
def get_active_df(session_id: Optional[str] = None) -> Optional[pd.DataFrame]:
    return get_session(session_id).active_df

def set_active_df(df: pd.DataFrame, session_id: Optional[str] = None):
    session = get_session(session_id)
    session.active_df = df
    # Also sync default module variable for legacy sync access
    global active_df
    active_df = df

def get_history_stack(session_id: Optional[str] = None) -> List[pd.DataFrame]:
    return get_session(session_id).history_stack

def push_to_history(df: pd.DataFrame, session_id: Optional[str] = None):
    session = get_session(session_id)
    session.history_stack.append(df)
    if len(session.history_stack) > 10:
        session.history_stack.pop(0)

def get_redo_stack(session_id: Optional[str] = None) -> List[pd.DataFrame]:
    return get_session(session_id).redo_stack

def get_action_history(session_id: Optional[str] = None) -> List[str]:
    return get_session(session_id).action_history

def get_redo_action_history(session_id: Optional[str] = None) -> List[str]:
    return get_session(session_id).redo_action_history

def get_active_model(session_id: Optional[str] = None):
    return get_session(session_id).active_model

def set_active_model(model, session_id: Optional[str] = None):
    session = get_session(session_id)
    session.active_model = model
    global active_model
    active_model = model

def get_active_model_metadata(session_id: Optional[str] = None) -> Optional[dict]:
    return get_session(session_id).active_model_metadata

def set_active_model_metadata(metadata: dict, session_id: Optional[str] = None):
    session = get_session(session_id)
    session.active_model_metadata = metadata
    global active_model_metadata
    active_model_metadata = metadata

def get_active_encoders(session_id: Optional[str] = None) -> dict:
    return get_session(session_id).active_encoders

def set_active_encoders(encoders: dict, session_id: Optional[str] = None):
    session = get_session(session_id)
    session.active_encoders = encoders
    global active_encoders
    active_encoders = encoders

def reset_state(new_file_path: str = None, session_id: Optional[str] = None):
    session = get_session(session_id)
    session.active_file_path = new_file_path
    session.history_stack.clear()
    session.redo_stack.clear()
    session.action_history.clear()
    session.redo_action_history.clear()
    session.active_model = None
    session.active_model_metadata = None
    session.active_encoders = {}

# Legacy module globals for absolute zero-regression safety
active_df: Optional[pd.DataFrame] = None
active_file_path: Optional[str] = None
history_stack: List[pd.DataFrame] = _default_session.history_stack
redo_stack: List[pd.DataFrame] = _default_session.redo_stack
action_history: List[str] = _default_session.action_history
redo_action_history: List[str] = _default_session.redo_action_history
active_model = None
active_model_metadata: Optional[dict] = None
active_encoders: dict = {}

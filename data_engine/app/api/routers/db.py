from fastapi import APIRouter, HTTPException
import pandas as pd
import numpy as np
import os
from ...core import state
from ...schemas.actions import DatabaseConnectRequest
from ...services.utils import get_df_summary
from sqlalchemy import create_engine, inspect

root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

router = APIRouter()

@router.post("/connect_db")
def connect_db(request: DatabaseConnectRequest):
    try:
        df = pd.DataFrame()
        # 1. PostgreSQL / Redshift / SQLite / MySQL
        if request.db_type in ["postgresql", "redshift", "sqlite", "mysql"]:
            if not request.query: raise HTTPException(status_code=400, detail="Query required")
            engine = create_engine(request.connection_string)
            with engine.connect() as connection:
                df = pd.read_sql(request.query, connection)
        
        # 2. MongoDB
        elif request.db_type == "mongodb":
            from pymongo import MongoClient
            client = MongoClient(request.connection_string)
            db = client.get_database()
            collection = db[request.collection]
            cursor = collection.find().limit(request.limit)
            df = pd.DataFrame(list(cursor))
            if '_id' in df.columns: df.drop(columns=['_id'], inplace=True)
            
        state.set_active_df(df)
        state.action_history = [f"Connected to {request.db_type}"]
        return get_df_summary(df)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/db/introspect")
def introspect_database(payload: dict):
    db_type = payload.get("db_type", "sqlite")
    conn_string = payload.get("connection_string", "")

    if not conn_string or conn_string.strip() == "":
        models_db = os.path.abspath(os.path.join(root_dir, "../server/models/users.db"))
        meta_db = os.path.abspath(os.path.join(root_dir, "metadata.db"))
        if os.path.exists(models_db):
            conn_string = f"sqlite:///{models_db}"
            db_type = "sqlite"
        elif os.path.exists(meta_db):
            conn_string = f"sqlite:///{meta_db}"
            db_type = "sqlite"
        else:
            conn_string = "sqlite:///:memory:"

    try:
        engine = create_engine(conn_string)
        inspector = inspect(engine)
        table_names = inspector.get_table_names()

        tables_data = []
        for t_name in table_names:
            columns_data = []
            try:
                cols = inspector.get_columns(t_name)
                for c in cols:
                    columns_data.append({
                        "name": c["name"],
                        "type": str(c["type"]),
                        "nullable": bool(c.get("nullable", True)),
                        "primary_key": bool(c.get("primary_key", False))
                    })
            except Exception:
                pass

            count = 0
            try:
                with engine.connect() as conn:
                    from sqlalchemy import text
                    res = conn.execute(text(f"SELECT COUNT(*) FROM {t_name}"))
                    count = res.scalar() or 0
            except Exception:
                pass

            tables_data.append({
                "name": t_name,
                "columns": columns_data,
                "row_count": count
            })

        return {
            "db_type": db_type,
            "connection_string": conn_string,
            "total_tables": len(tables_data),
            "tables": tables_data
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Database introspection failed: {str(e)}")

@router.post("/db/preview_table")
def preview_table(payload: dict):
    conn_string = payload.get("connection_string", "")
    table_name = payload.get("table_name")
    limit = int(payload.get("limit", 20))

    if not table_name:
        raise HTTPException(status_code=400, detail="table_name is required")

    try:
        engine = create_engine(conn_string)
        query = f"SELECT * FROM {table_name} LIMIT {limit}"
        with engine.connect() as conn:
            df = pd.read_sql(query, conn)
            clean_df = df.replace([np.inf, -np.inf], None)
            records = clean_df.where(pd.notnull(clean_df), None).to_dict(orient="records")
            return {
                "table_name": table_name,
                "total_rows": len(df),
                "columns": list(df.columns),
                "preview": records
            }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


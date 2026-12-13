from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import FileResponse, JSONResponse
import pandas as pd
import numpy as np
import os
import joblib
import json
import sys
import uuid
import re
import io
import traceback
from typing import Optional, Dict, Any, List
# Ensure the root data_engine directory is in sys.path
root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if root_dir not in sys.path:
    sys.path.append(root_dir)

from ...core import state
from ...schemas.actions import TrainRequest, PredictRequest, DriversRequest, AIConfigRequest

router = APIRouter()

def _load_model_artifacts():
    models_dir = os.path.join(root_dir, "models")
    model_path = os.path.join(models_dir, "model.pkl") if os.path.exists(os.path.join(models_dir, "model.pkl")) else "models/model.pkl"
    metadata_path = os.path.join(models_dir, "metadata.json") if os.path.exists(os.path.join(models_dir, "metadata.json")) else "models/metadata.json"
    encoders_path = os.path.join(models_dir, "encoders.pkl") if os.path.exists(os.path.join(models_dir, "encoders.pkl")) else "models/encoders.pkl"

    model = state.get_active_model()
    if model is None and os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            state.set_active_model(model)
        except Exception as e:
            print(f"[Warning] Failed to load model.pkl: {e}")

    metadata = state.get_active_model_metadata()
    if not metadata and os.path.exists(metadata_path):
        try:
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
                state.set_active_model_metadata(metadata)
        except Exception as e:
            print(f"[Warning] Failed to load metadata.json: {e}")

    encoders = state.get_active_encoders() if hasattr(state, "get_active_encoders") else {}
    if not encoders and os.path.exists(encoders_path):
        try:
            encoders = joblib.load(encoders_path)
            if hasattr(state, "set_active_encoders"):
                state.set_active_encoders(encoders)
        except Exception as e:
            print(f"[Warning] Failed to load encoders.pkl: {e}")

    return model, metadata, encoders


@router.post("/train")
def train_model(request: TrainRequest):
    df = state.get_active_df()
    if df is None: raise HTTPException(status_code=400, detail="No data loaded")
    
    # Lazy imports to save memory
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso, RidgeClassifier
    from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier, AdaBoostRegressor, AdaBoostClassifier
    from sklearn.svm import SVR, SVC
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
    from sklearn.preprocessing import LabelEncoder
    from sklearn.cluster import KMeans
    
    try:
        df = df.copy()
        
        # 1. Parse and coerce numeric string columns (features and target) before dropping nulls.
        # This resolves cases where rating or other continuous values are loaded as string object columns.
        cols_to_check = list(request.feature_columns)
        if request.target_column not in cols_to_check:
            cols_to_check.append(request.target_column)

        import re
        def extract_first_number(val):
            if pd.isna(val) or val is None:
                return np.nan
            # Extract first float or int (e.g. '4.1 • 52 mins' -> 4.1, '4 • 34 mins' -> 4.0)
            match = re.search(r'[-+]?\d*\.\d+|\d+', str(val))
            if match:
                try:
                    return float(match.group())
                except ValueError:
                    return np.nan
            return np.nan

        for col in cols_to_check:
            if not pd.api.types.is_numeric_dtype(df[col]):
                # Attempt direct conversion first, fallback to regex digit extraction
                coerced = pd.to_numeric(df[col], errors='coerce')
                if coerced.notna().sum() / len(df) < 0.8 if len(df) > 0 else True:
                    coerced = df[col].apply(extract_first_number)
                
                non_nan_ratio = coerced.notna().sum() / len(df) if len(df) > 0 else 0
                if col == request.target_column and request.problem_type == "regression":
                    # Only coerce target if it is actually numeric-ish (>80% numbers)
                    if non_nan_ratio > 0.8:
                        df[col] = coerced
                else:
                    if non_nan_ratio > 0.8:
                        df[col] = coerced

        # 2. Cleaning - now dropna will also drop rows with invalid coerced values (e.g. "N/A" -> NaN)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df = df.dropna(subset=[request.target_column] + request.feature_columns)

        if df.empty:
            raise ValueError("All rows contain missing values in the selected columns. Please clean your data first.")
        
        original_dtypes = {col: str(df[col].dtype) for col in request.feature_columns}
        
        # 3. Encoding - encode any remaining categorical feature columns
        encoders = {}
        for col in request.feature_columns:
            if not pd.api.types.is_numeric_dtype(df[col]):
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                encoders[col] = le
        
        X = df[request.feature_columns]
        
        # Clustering
        if request.problem_type == "clustering":
            model = KMeans(n_clusters=3)
            model.fit(X)
            df['Cluster'] = model.labels_
            return {"clusters": df[['Cluster']].head(20).to_dict(orient='records')}

        # Regression/Classification Target Setup
        y = df[request.target_column]

        if request.problem_type == "regression" and not pd.api.types.is_numeric_dtype(y):
            # If target is still non-numeric, fallback to classification
            request.problem_type = "classification"

        if request.problem_type == "classification" and pd.api.types.is_numeric_dtype(y):
            # If target is numeric but continuous, classification will fail.
            if y.nunique() > 20: # arbitrary threshold for continuous
                raise ValueError("Target variable appears to be continuous, but problem type is classification. Please use regression or bin the target variable.")

        if request.problem_type == "classification":
            # Prevent OOM/timeouts by automatically grouping rare categories
            if y.nunique() > 50:
                top_classes = y.value_counts().nlargest(49).index
                y = y.where(y.isin(top_classes), 'Other')

        if not pd.api.types.is_numeric_dtype(y):
             le_target = LabelEncoder()
             y = le_target.fit_transform(y.astype(str))
             encoders[request.target_column] = le_target

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=request.test_size)
        
        if len(X_train) == 0 or len(X_test) == 0:
            raise ValueError("Not enough data to split into training and testing sets.")

        # Define model mappings
        if request.problem_type == "regression":
            algo_map = {
                "linear": LinearRegression(),
                "ridge": Ridge(),
                "lasso": Lasso(),
                "dt": DecisionTreeRegressor(max_depth=10),
                "rf": RandomForestRegressor(n_estimators=20, max_depth=10),
                "gbr": GradientBoostingRegressor(n_estimators=20, max_depth=5),
                "ada": AdaBoostRegressor(n_estimators=20),
                "svr": SVR(max_iter=1000)
            }
            pretty_names = {
                "linear": "Linear Regression",
                "ridge": "Ridge Regression (L2)",
                "lasso": "Lasso Regression (L1)",
                "dt": "Decision Tree",
                "rf": "Random Forest",
                "gbr": "Gradient Boosting",
                "ada": "AdaBoost",
                "svr": "Support Vector Regression (SVR)"
            }
        else:
            algo_map = {
                "logistic": LogisticRegression(max_iter=200),
                "nb": GaussianNB(),
                "dt": DecisionTreeClassifier(max_depth=10),
                "rf": RandomForestClassifier(n_estimators=20, max_depth=10),
                "gbc": GradientBoostingClassifier(n_estimators=20, max_depth=5),
                "ada": AdaBoostClassifier(n_estimators=20),
                "knn": KNeighborsClassifier(),
                "svm": SVC(probability=True, max_iter=1000)
            }
            pretty_names = {
                "logistic": "Logistic Regression",
                "nb": "Naive Bayes (Gaussian)",
                "dt": "Decision Tree",
                "rf": "Random Forest",
                "gbc": "Gradient Boosting",
                "ada": "AdaBoost",
                "knn": "K-Nearest Neighbors (KNN)",
                "svm": "Support Vector Machine (SVM)"
            }

        # Default to all available algorithms for the task if none specified
        selected_algos = request.algorithms if request.algorithms else list(algo_map.keys())
        
        trained_models = {}
        metrics_dict = {}
        preds_dict = {}
        comparison_list = []
        
        for algo_name in selected_algos:
            if algo_name not in algo_map:
                continue
            model_inst = algo_map[algo_name]
            try:
                model_inst.fit(X_train, y_train)
                preds_val = model_inst.predict(X_test)
                
                if request.problem_type == "regression":
                    r2 = float(r2_score(y_test, preds_val))
                    mse = float(mean_squared_error(y_test, preds_val))
                    metrics = {"r2": r2, "mse": mse}
                    score = r2
                else:
                    acc = float(accuracy_score(y_test, preds_val))
                    metrics = {"accuracy": acc}
                    score = acc
                    
                trained_models[algo_name] = model_inst
                metrics_dict[algo_name] = metrics
                preds_dict[algo_name] = preds_val
                
                comparison_list.append({
                    "algorithm": pretty_names.get(algo_name, algo_name),
                    "metrics": metrics,
                    "score": score
                })
            except Exception as train_err:
                print(f"Failed to train {algo_name}: {train_err}")
                
        if not trained_models:
            raise ValueError("All selected algorithms failed to train. Please check your data features and target.")
            
        # Select best model based on score (R2 or Accuracy)
        comparison_list = sorted(comparison_list, key=lambda x: x["score"], reverse=True)
        best_algo_item = comparison_list[0]
        best_algo_key = [k for k, v in pretty_names.items() if v == best_algo_item["algorithm"]][0]
        
        model = trained_models[best_algo_key]
        preds = preds_dict[best_algo_key]
        
        # Prepare actual and predictions preview lists, decoding classification labels if encoded
        actual_list = (y_test if isinstance(y_test, pd.Series) else pd.Series(y_test)).head(10).tolist()
        preds_list = preds[:10].tolist()
        
        if request.target_column in encoders:
            try:
                le_target = encoders[request.target_column]
                actual_list = [str(x) for x in le_target.inverse_transform(actual_list)]
                preds_list = [str(x) for x in le_target.inverse_transform(preds_list)]
            except Exception as e:
                print(f"Warning: Failed to decode previews: {e}")
                
        # Clean comparison list scores for response
        for item in comparison_list:
            item.pop("score", None)
            
        # Prepare Response Data
        response_data = {
            "target_column": request.target_column,
            "problem_type": request.problem_type,
            "metrics": metrics_dict[best_algo_key],
            "best_algorithm": pretty_names[best_algo_key],
            "download_available": True,
            "actual_preview": [float(v) if isinstance(v, (np.generic, np.ndarray)) else v for v in actual_list],
            "predictions_preview": [float(v) if isinstance(v, (np.generic, np.ndarray)) else v for v in preds_list],
            "comparison": comparison_list,
            "feature_importance": {},
            "classification_report": {},
            "features": list(X.columns),
            "feature_types": original_dtypes
        }
        
        # Add classification report if classification
        if request.problem_type != "regression":
            from sklearn.metrics import classification_report
            report = classification_report(y_test, preds, output_dict=True)
            def sanitize_dict(d):
                return {k: float(v) if isinstance(v, (np.generic, np.ndarray)) else (sanitize_dict(v) if isinstance(v, dict) else v) for k, v in d.items()}
            response_data["classification_report"] = sanitize_dict(report)

        # Feature Importance
        if hasattr(model, "feature_importances_"):
            imps = model.feature_importances_
            feat_imp = {f: float(i) for f, i in zip(X.columns, imps)}
            feat_imp = dict(sorted(feat_imp.items(), key=lambda item: item[1], reverse=True))
            response_data["feature_importance"] = feat_imp
        elif hasattr(model, "coef_"):
            coefs = model.coef_
            if len(coefs.shape) > 1:
                coef_abs = np.mean(np.abs(coefs), axis=0)
            else:
                coef_abs = np.abs(coefs)
            feat_imp = {f: float(i) for f, i in zip(X.columns, coef_abs)}
            feat_imp = dict(sorted(feat_imp.items(), key=lambda item: item[1], reverse=True))
            response_data["feature_importance"] = feat_imp

        # Save Model & Metadata & Encoders
        if not os.path.exists("models"): os.makedirs("models")
        joblib.dump(model, "models/model.pkl")
        joblib.dump(encoders, "models/encoders.pkl")
        
        # Save metadata to disk for persistence
        try:
            with open("models/metadata.json", "w") as f:
                json.dump(response_data, f)
        except Exception as e:
            print(f"Warning: Failed to save metadata to disk: {e}")

        state.set_active_model(model)
        state.set_active_model_metadata(response_data)
        
        return response_data
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/model/download")
def download_model():
    models_dir = os.path.join(root_dir, "models")
    model_path = os.path.join(models_dir, "model.pkl") if os.path.exists(os.path.join(models_dir, "model.pkl")) else "models/model.pkl"
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail="No trained model found")
    return FileResponse(model_path, media_type='application/octet-stream', filename="model.pkl")

@router.get("/model/metadata")
def get_model_metadata():
    metadata = state.get_active_model_metadata()
    if metadata is None:
        # Try loading from disk
        models_dir = os.path.join(root_dir, "models")
        metadata_path = os.path.join(models_dir, "metadata.json") if os.path.exists(os.path.join(models_dir, "metadata.json")) else "models/metadata.json"
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                state.set_active_model_metadata(metadata)
            except Exception:
                raise HTTPException(status_code=500, detail="Failed to load metadata from disk")
        
    if metadata is None:
        raise HTTPException(status_code=404, detail="No model metadata found. Please train a model or run the AI Agent first.")
    
    # Standardize metadata attributes so frontend can consume seamlessly
    features = metadata.get("features") or metadata.get("feature_columns") or []
    target = metadata.get("target") or metadata.get("target_column") or ""
    model_type = metadata.get("type") or metadata.get("model_type") or metadata.get("model_name") or "Trained Model"
    problem_type = metadata.get("problem_type") or ("classification" if metadata.get("is_classifier") else "regression")
    is_classifier = metadata.get("is_classifier", problem_type == "classification")
    feature_types = metadata.get("feature_types") or {}

    active_df = state.get_active_df()
    dataset_loaded = active_df is not None and not active_df.empty
    matched_features = []
    if dataset_loaded:
        df_cols = set(active_df.columns)
        matched_features = [f for f in features if f in df_cols]
    else:
        matched_features = features

    enriched = dict(metadata)
    enriched.update({
        "features": features,
        "feature_columns": features,
        "target": target,
        "target_column": target,
        "type": model_type,
        "model_type": model_type,
        "model_name": model_type,
        "is_classifier": is_classifier,
        "problem_type": problem_type,
        "feature_types": feature_types,
        "dataset_loaded": True, # If metadata exists, allow prediction testing
        "matched_features": matched_features
    })
    return enriched

@router.post("/model/predict")
def predict_model(request: PredictRequest):
    model = state.get_active_model()
    models_dir = os.path.join(root_dir, "models")
    model_path = os.path.join(models_dir, "model.pkl") if os.path.exists(os.path.join(models_dir, "model.pkl")) else "models/model.pkl"
    metadata_path = os.path.join(models_dir, "metadata.json") if os.path.exists(os.path.join(models_dir, "metadata.json")) else "models/metadata.json"
    encoders_path = os.path.join(models_dir, "encoders.pkl") if os.path.exists(os.path.join(models_dir, "encoders.pkl")) else "models/encoders.pkl"

    if model is None:
        if os.path.exists(model_path):
            try:
                model = joblib.load(model_path)
                state.set_active_model(model)
            except Exception:
                raise HTTPException(status_code=400, detail="Failed to load model from disk")
        else:
            raise HTTPException(status_code=400, detail="No model trained yet. Please train a model or run the AI Agent.")
    
    try:
        metadata = state.get_active_model_metadata()
        if not metadata and os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                    state.set_active_model_metadata(metadata)
            except Exception:
                pass
        
        feature_cols = []
        if metadata:
            feature_cols = metadata.get("features") or metadata.get("feature_columns") or []
        if not feature_cols:
            feature_cols = list(request.inputs.keys())

        # Construct input vector matching exact feature columns expected by the trained model
        input_data = {}
        for col in feature_cols:
            val = request.inputs.get(col)
            # Synthesize missing ratio feature on the fly if raw inputs are available
            if val is None and "_div_" in col:
                parts = col.split("_div_")
                if len(parts) == 2 and parts[0] in request.inputs and parts[1] in request.inputs:
                    try:
                        v1 = float(request.inputs[parts[0]])
                        v2 = float(request.inputs[parts[1]])
                        val = v1 / (abs(v2) + 1e-5)
                    except Exception:
                        val = 0.0
            # Synthesize missing log1p feature on the fly if raw inputs are available
            elif val is None and col.endswith("_log1p"):
                base_col = col[:-6]
                if base_col in request.inputs:
                    try:
                        val = np.log1p(max(0.0, float(request.inputs[base_col])))
                    except Exception:
                        val = 0.0
            
            if val is None or val == '':
                val = 0.0
            input_data[col] = [val]

        input_df = pd.DataFrame(input_data)
        
        # Load encoders (check state first, then disk)
        encoders = state.get_active_encoders() if hasattr(state, "get_active_encoders") else {}
        if not encoders and os.path.exists(encoders_path):
            try:
                encoders = joblib.load(encoders_path)
            except Exception:
                encoders = {}
                
        # Apply encoding logic using the saved encoders
        for col in input_df.columns:
            if col in encoders:
                try:
                    le = encoders[col]
                    known_classes = set(le.classes_)
                    mapped = []
                    for val in input_df[col]:
                        val_str = str(val)
                        if val in known_classes:
                            mapped.append(le.transform([val])[0])
                        elif val_str in known_classes:
                            mapped.append(le.transform([val_str])[0])
                        else:
                            mapped.append(0) # Fallback for unknown category
                    input_df[col] = mapped
                except Exception as e:
                    print(f"Encoder error for col {col}: {e}")
                    input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)
            elif not pd.api.types.is_numeric_dtype(input_df[col]):
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)

        # Run inference
        prediction = model.predict(input_df)
        pred_val = prediction[0]
        if isinstance(pred_val, (np.generic, np.ndarray)):
            pred_val = pred_val.item()
            
        # Probability estimation for classifiers
        probability = None
        if hasattr(model, "predict_proba"):
            try:
                probas = model.predict_proba(input_df)[0]
                probability = float(np.max(probas))
            except Exception:
                pass

        # If target column was encoded, decode the prediction back to its string representation
        target_col = None
        if metadata:
            target_col = metadata.get("target") or metadata.get("target_column")
        if target_col and target_col in encoders:
            try:
                le = encoders[target_col]
                pred_idx = int(round(pred_val))
                if 0 <= pred_idx < len(le.classes_):
                    pred_val = str(le.inverse_transform([pred_idx])[0])
            except Exception as e:
                print(f"Failed to decode prediction target: {e}")

        response_payload = {
            "prediction": pred_val,
            "target": target_col,
            "model_type": metadata.get("type") or metadata.get("model_type") or metadata.get("model_name") or type(model).__name__
        }
        if probability is not None:
            response_payload["probability"] = round(probability, 4)
        return response_payload
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@router.post("/model/predict_batch")
async def predict_batch(
    file: Optional[UploadFile] = File(None),
    file_path: Optional[str] = Form(None),
    column_mapping: Optional[str] = Form(None),
    request: Request = None
):
    model, metadata, encoders = _load_model_artifacts()
    if model is None:
        raise HTTPException(status_code=400, detail="No trained model found. Please train a model via AutoML Studio or the AI Agent first.")

    # Read uploaded file or local file_path or JSON fallback
    df = None
    original_filename = "batch_input.csv"
    try:
        if file is not None and file.filename:
            original_filename = file.filename
            contents = await file.read()
            ext = os.path.splitext(file.filename)[1].lower()
            if ext in [".xlsx", ".xls"]:
                df = pd.read_excel(io.BytesIO(contents))
            else:
                df = pd.read_csv(io.BytesIO(contents))
        elif file_path:
            original_filename = os.path.basename(file_path)
            ext = os.path.splitext(file_path)[1].lower()
            if ext in [".xlsx", ".xls"]:
                df = pd.read_excel(file_path)
            else:
                df = pd.read_csv(file_path)
        elif request is not None:
            try:
                body = await request.json()
                if "file_path" in body:
                    fp = body["file_path"]
                    original_filename = os.path.basename(fp)
                    ext = os.path.splitext(fp)[1].lower()
                    if ext in [".xlsx", ".xls"]:
                        df = pd.read_excel(fp)
                    else:
                        df = pd.read_csv(fp)
                if "column_mapping" in body:
                    cm = body["column_mapping"]
                    column_mapping = json.dumps(cm) if isinstance(cm, dict) else str(cm)
            except Exception:
                pass
    except Exception as read_err:
        raise HTTPException(status_code=400, detail=f"Failed to parse input file: {str(read_err)}")

    if df is None or len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file contains no rows or could not be read.")

    # Apply column mapping if provided
    mapped_features = []
    if column_mapping:
        try:
            mapping_dict = json.loads(column_mapping) if isinstance(column_mapping, str) else column_mapping
            if isinstance(mapping_dict, dict):
                df = df.rename(columns=mapping_dict)
                mapped_features = list(mapping_dict.keys())
        except Exception as map_err:
            print(f"[Warning] Failed to apply column mapping: {map_err}")

    feature_cols = []
    if metadata:
        feature_cols = metadata.get("features") or metadata.get("feature_columns") or []
    if not feature_cols:
        feature_cols = [c for c in df.columns if c not in ["Prediction", "Confidence_Score", "id", "ID"]]

    target_col = metadata.get("target") or metadata.get("target_column") if metadata else None
    is_classifier = metadata.get("is_classifier") or metadata.get("problem_type") == "classification" if metadata else hasattr(model, "predict_proba")

    # Column Validation & Dynamic Synthetic Features
    available_cols = set(df.columns)
    missing_cols = []
    for col in feature_cols:
        if col not in available_cols:
            if "_div_" in col:
                parts = col.split("_div_")
                if len(parts) == 2 and parts[0] in df.columns and parts[1] in df.columns:
                    try:
                        v1 = pd.to_numeric(df[parts[0]], errors='coerce').fillna(0)
                        v2 = pd.to_numeric(df[parts[1]], errors='coerce').fillna(0)
                        df[col] = v1 / (v2.abs() + 1e-5)
                        available_cols.add(col)
                        continue
                    except Exception:
                        pass
            elif col.endswith("_log1p"):
                base_col = col[:-6]
                if base_col in df.columns:
                    try:
                        base_val = pd.to_numeric(df[base_col], errors='coerce').fillna(0)
                        df[col] = np.log1p(np.maximum(0.0, base_val))
                        available_cols.add(col)
                        continue
                    except Exception:
                        pass
            missing_cols.append(col)

    if len(missing_cols) > len(feature_cols) * 0.7 and len(feature_cols) > 0:
        raise HTTPException(
            status_code=400,
            detail=f"Incompatible dataset: {len(missing_cols)} of {len(feature_cols)} required features are missing. Missing: {', '.join(missing_cols[:5])}"
        )

    # Prepare feature matrix X for inference
    X_matrix = pd.DataFrame(index=df.index)
    for col in feature_cols:
        if col in df.columns:
            series = df[col]
            if col in encoders:
                try:
                    le = encoders[col]
                    known = set(le.classes_)
                    mapped = [le.transform([v])[0] if v in known or str(v) in known else 0 for v in series]
                    X_matrix[col] = mapped
                except Exception:
                    X_matrix[col] = pd.to_numeric(series, errors='coerce').fillna(0)
            elif not pd.api.types.is_numeric_dtype(series):
                X_matrix[col] = pd.to_numeric(series, errors='coerce').fillna(0)
            else:
                X_matrix[col] = pd.to_numeric(series, errors='coerce').fillna(0)
        else:
            X_matrix[col] = 0.0

    # Execute batch predictions in chunks to protect memory
    try:
        total_rows = len(X_matrix)
        chunk_size = 20000
        predictions_list = []
        confidences_list = []
        has_proba = hasattr(model, "predict_proba")

        for start_idx in range(0, total_rows, chunk_size):
            end_idx = min(start_idx + chunk_size, total_rows)
            chunk = X_matrix.iloc[start_idx:end_idx]
            preds = model.predict(chunk)
            predictions_list.extend(preds)

            if has_proba:
                try:
                    probas = model.predict_proba(chunk)
                    confidences_list.extend(np.max(probas, axis=1))
                except Exception:
                    pass

        raw_predictions = np.array(predictions_list)

        decoded_predictions = []
        if target_col and target_col in encoders:
            try:
                target_le = encoders[target_col]
                for p in raw_predictions:
                    idx = int(round(p)) if isinstance(p, (int, float, np.number)) else 0
                    if 0 <= idx < len(target_le.classes_):
                        decoded_predictions.append(str(target_le.classes_[idx]))
                    else:
                        decoded_predictions.append(str(p))
            except Exception:
                decoded_predictions = [float(p) if isinstance(p, (np.floating, float)) else str(p) for p in raw_predictions]
        else:
            decoded_predictions = [float(p) if isinstance(p, (np.floating, float)) else str(p) for p in raw_predictions]

    except Exception as pred_err:
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {str(pred_err)}")

    # Attach prediction and confidence columns
    scored_df = df.copy()
    scored_df["Prediction"] = decoded_predictions
    if len(confidences_list) == len(decoded_predictions):
        scored_df["Confidence_Score"] = [round(float(c), 4) for c in confidences_list]

    scored_dir = os.path.join(root_dir, "temp", "scored")
    os.makedirs(scored_dir, exist_ok=True)
    batch_id = str(uuid.uuid4())
    scored_csv_path = os.path.join(scored_dir, f"{batch_id}.csv")
    scored_df.to_csv(scored_csv_path, index=False)

    class_distribution = {}
    regression_summary = {}
    if is_classifier:
        counts = pd.Series(decoded_predictions).value_counts()
        for k, v in counts.items():
            class_distribution[str(k)] = {
                "count": int(v),
                "percentage": round(float(v) / total_rows * 100, 2)
            }
    else:
        num_preds = [float(p) for p in raw_predictions if isinstance(p, (int, float, np.number))]
        if num_preds:
            regression_summary = {
                "mean": round(float(np.mean(num_preds)), 4),
                "min": round(float(np.min(num_preds)), 4),
                "max": round(float(np.max(num_preds)), 4),
                "std": round(float(np.std(num_preds)), 4)
            }

    # Clean preview records
    preview_df = scored_df.head(25).replace([np.inf, -np.inf], None)
    preview_rows = preview_df.where(pd.notnull(preview_df), None).to_dict(orient="records")

    return {
        "batch_id": batch_id,
        "total_records": total_rows,
        "filename": original_filename,
        "target": target_col,
        "is_classifier": is_classifier,
        "model_type": metadata.get("type") or metadata.get("model_name") or type(model).__name__,
        "class_distribution": class_distribution,
        "regression_summary": regression_summary,
        "preview": preview_rows,
        "columns": list(scored_df.columns),
        "expected_features": feature_cols,
        "missing_features": missing_cols,
        "mapped_features": mapped_features,
        "download_url": f"/model/download_batch/{batch_id}"
    }

@router.get("/model/download_batch/{batch_id}")
def download_batch(batch_id: str):
    if not re.match(r"^[a-zA-Z0-9\-]+$", batch_id):
        raise HTTPException(status_code=400, detail="Invalid batch ID format")

    scored_dir = os.path.join(root_dir, "temp", "scored")
    csv_path = os.path.join(scored_dir, f"{batch_id}.csv")
    if not os.path.exists(csv_path):
        raise HTTPException(status_code=404, detail="Batch result file not found or expired")

    return FileResponse(
        csv_path,
        media_type="text/csv",
        filename=f"nexusdash_scored_{batch_id[:8]}.csv"
    )

@router.post("/model/explain_prediction")
def explain_prediction(request: PredictRequest):
    model, metadata, encoders = _load_model_artifacts()
    if model is None:
        raise HTTPException(status_code=400, detail="No active model loaded")

    feature_cols = []
    if metadata:
        feature_cols = metadata.get("features") or metadata.get("feature_columns") or []
    if not feature_cols:
        feature_cols = list(request.inputs.keys())

    input_data = {}
    for col in feature_cols:
        val = request.inputs.get(col)
        if val is None and "_div_" in col:
            parts = col.split("_div_")
            if len(parts) == 2 and parts[0] in request.inputs and parts[1] in request.inputs:
                try:
                    val = float(request.inputs[parts[0]]) / (abs(float(request.inputs[parts[1]])) + 1e-5)
                except Exception:
                    val = 0.0
        elif val is None and col.endswith("_log1p"):
            base_col = col[:-6]
            if base_col in request.inputs:
                try:
                    val = np.log1p(max(0.0, float(request.inputs[base_col])))
                except Exception:
                    val = 0.0
        if val is None or val == '':
            val = 0.0
        input_data[col] = [val]

    input_df = pd.DataFrame(input_data)
    for col in input_df.columns:
        if col in encoders:
            try:
                le = encoders[col]
                val = input_df[col].iloc[0]
                if val in set(le.classes_):
                    input_df[col] = [le.transform([val])[0]]
                elif str(val) in set(le.classes_):
                    input_df[col] = [le.transform([str(val)])[0]]
                else:
                    input_df[col] = [0]
            except Exception:
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)
        elif not pd.api.types.is_numeric_dtype(input_df[col]):
            input_df[col] = pd.to_numeric(input_df[col], errors='coerce').fillna(0)

    pred_raw = model.predict(input_df)[0]
    if isinstance(pred_raw, (np.generic, np.ndarray)):
        pred_raw = pred_raw.item()

    is_classifier = metadata.get("is_classifier") or metadata.get("problem_type") == "classification" if metadata else hasattr(model, "predict_proba")
    base_val = 0.5 if is_classifier else float(pred_raw)
    drivers = []
    explainer_method = "Attribution Explainer"

    shap_success = False
    try:
        import shap
        explainer = None
        model_name = type(model).__name__.lower()
        if any(t in model_name for t in ["forest", "tree", "gradient", "boost", "xgb", "lgb"]):
            explainer = shap.TreeExplainer(model)
            explainer_method = "SHAP TreeExplainer"
        elif any(t in model_name for t in ["linear", "ridge", "lasso", "logistic"]):
            explainer = shap.LinearExplainer(model, input_df)
            explainer_method = "SHAP LinearExplainer"
        else:
            explainer = shap.Explainer(model, input_df)
            explainer_method = "SHAP Explainer"

        if explainer is not None:
            shap_values = explainer(input_df)
            vals = shap_values.values[0]
            if len(vals.shape) > 1:
                vals = vals[:, 1] if vals.shape[1] > 1 else vals[:, 0]
            if hasattr(shap_values, "base_values"):
                bv = shap_values.base_values[0]
                if isinstance(bv, (np.ndarray, list)):
                    bv = bv[1] if len(bv) > 1 else bv[0]
                base_val = float(bv)

            for col, val, shap_val in zip(feature_cols, input_df.iloc[0], vals):
                c = float(shap_val)
                drivers.append({
                    "feature": col,
                    "value": str(request.inputs.get(col, val)),
                    "contribution": round(c, 4),
                    "impact": "positive" if c >= 0 else "negative",
                    "abs_contribution": abs(round(c, 4))
                })
            shap_success = True
    except Exception as shap_err:
        print(f"[SHAP Fallback] Using analytical attribution: {shap_err}")

    if not shap_success:
        feat_importances = getattr(model, "feature_importances_", None)
        coefs = getattr(model, "coef_", None)
        active_df = state.get_active_df()

        for idx, col in enumerate(feature_cols):
            val = float(input_df[col].iloc[0]) if pd.api.types.is_numeric_dtype(input_df[col]) else 0.0
            mean_val = float(active_df[col].mean()) if (active_df is not None and col in active_df.columns and pd.api.types.is_numeric_dtype(active_df[col])) else 0.0
            std_val = float(active_df[col].std()) if (active_df is not None and col in active_df.columns and pd.api.types.is_numeric_dtype(active_df[col]) and active_df[col].std() > 0) else 1.0

            z_score = (val - mean_val) / (std_val + 1e-5)
            weight = 1.0 / max(1, len(feature_cols))

            if feat_importances is not None and idx < len(feat_importances):
                weight = float(feat_importances[idx])
                contrib = z_score * weight * (1.0 if z_score >= 0 else -1.0)
            elif coefs is not None:
                c = coefs[0][idx] if len(coefs.shape) > 1 else coefs[idx]
                contrib = (val - mean_val) * float(c)
            else:
                contrib = z_score * weight

            drivers.append({
                "feature": col,
                "value": str(request.inputs.get(col, val)),
                "contribution": round(float(contrib), 4),
                "impact": "positive" if contrib >= 0 else "negative",
                "abs_contribution": abs(round(float(contrib), 4))
            })

    drivers.sort(key=lambda d: d["abs_contribution"], reverse=True)
    top_positive = [d for d in drivers if d["contribution"] > 0][:5]
    top_negative = [d for d in drivers if d["contribution"] < 0][:5]

    return {
        "explainer_method": explainer_method,
        "base_value": round(float(base_val), 4),
        "prediction": pred_raw,
        "drivers": drivers[:12],
        "top_positive": top_positive,
        "top_negative": top_negative
    }

@router.post("/ai/configure")
def configure_ai(request: AIConfigRequest):
    df = state.get_active_df()
    if df is None: raise HTTPException(status_code=400, detail="No data loaded")
    try:
        # Dynamic import of ai_engine (as in eda.py)
        import sys
        sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../")))
        from ai_engine import suggest_model_config
        
        return suggest_model_config(df, request.goal)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
@router.post("/analyze/drivers")
def analyze_drivers(request: DriversRequest):
    df = state.get_active_df()
    if df is None: raise HTTPException(status_code=400, detail="No data loaded")
    try:
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        
        target = request.target_column
        df = df.dropna(subset=[target])
        X = df.drop(columns=[target]).select_dtypes(include=np.number).fillna(0)
        y = df[target]
        
        if X.empty:
            raise ValueError("No numeric features available to analyze drivers.")
            
        is_regression = pd.api.types.is_numeric_dtype(y)
        
        if not is_regression: 
            if y.nunique() > 50:
                raise ValueError(f"Target variable '{target}' has too many unique categories ({y.nunique()}) for driver analysis.")
            y = y.astype(str)
            model = RandomForestClassifier(n_estimators=50, max_depth=10, n_jobs=1)
        else:
            model = RandomForestRegressor(n_estimators=50, max_depth=10, n_jobs=1)
        
        model.fit(X, y)
        
        imps = model.feature_importances_
        drivers = [{"feature": f, "importance": float(i)} for f, i in zip(X.columns, imps)]
        drivers.sort(key=lambda x: x['importance'], reverse=True)
        
        return {
            "target": target,
            "problem_type": "Regression" if is_regression else "Classification",
            "drivers": drivers
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

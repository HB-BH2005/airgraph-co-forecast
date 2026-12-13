"""Shared model storage for Streamlit deployments using Supabase."""
from __future__ import annotations

import io
import json
import os
import warnings
from pathlib import Path

import joblib
import sklearn
import streamlit as st


BUCKET = "shared-models"
TABLE = "shared_models"


class ModelStoreError(RuntimeError):
    """A Supabase model-catalog or storage operation failed."""


def _secret(name: str) -> str | None:
    value = os.environ.get(name)
    if value:
        return value
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return str(value).strip() if value else None


def _credentials() -> tuple[str | None, str | None]:
    url = _secret("SUPABASE_URL")
    key = (_secret("SUPABASE_SECRET_KEY") or _secret("SUPABASE_SERVICE_ROLE_KEY")
           or _secret("SUPABASE_KEY"))
    return url, key


def supabase_is_configured() -> bool:
    url, key = _credentials()
    if bool(url) != bool(key):
        raise ModelStoreError(
            "Configure both SUPABASE_URL and SUPABASE_SECRET_KEY in Streamlit Secrets."
        )
    return bool(url and key)


@st.cache_resource(show_spinner=False)
def _client(url: str, key: str):
    try:
        from supabase import create_client
    except ImportError as exc:
        raise ModelStoreError("Add the 'supabase' package to requirements.txt and redeploy.") from exc
    try:
        return create_client(url, key)
    except Exception as exc:
        raise ModelStoreError(f"Could not connect to Supabase: {exc}") from exc


def supabase_client():
    url, key = _credentials()
    if not url or not key:
        raise ModelStoreError("Supabase is not configured. Add its URL and server key to Streamlit Secrets.")
    return _client(url, key)


def list_shared_models() -> dict:
    """Return a model-id -> metadata mapping for every shared model."""
    try:
        response = (
            supabase_client()
            .table(TABLE)
            .select("id,name,model_path,metadata_path,meta,created_at")
            .order("created_at", desc=True)
            .execute()
        )
        rows = response.data or []
    except Exception as exc:
        if isinstance(exc, ModelStoreError):
            raise
        raise ModelStoreError(f"Could not read the shared model catalog: {exc}") from exc

    out = {}
    for row in rows:
        meta = dict(row["meta"])
        meta["_display_name"] = row["name"]
        meta["_storage_backend"] = "supabase"
        meta["_registry_created_at"] = row["created_at"]
        out[str(row["id"])] = meta
    return out


def publish_model(name: str, model_file: Path, metadata_file: Path) -> str:
    """Upload a newly trained model and register it for all app users."""
    import uuid

    model_file, metadata_file = Path(model_file), Path(metadata_file)
    try:
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelStoreError(f"The trained model metadata could not be read: {exc}") from exc

    model_id = str(uuid.uuid4())
    model_path = f"{model_id}/model.joblib"
    metadata_path = f"{model_id}/metadata.json"
    client = supabase_client()
    storage = client.storage.from_(BUCKET)
    uploaded = []

    try:
        with model_file.open("rb") as artifact:
            storage.upload(
                path=model_path,
                file=artifact,
                file_options={"upsert": "false", "content-type": "application/octet-stream"},
            )
        uploaded.append(model_path)

        with metadata_file.open("rb") as artifact:
            storage.upload(
                path=metadata_path,
                file=artifact,
                file_options={"upsert": "false", "content-type": "application/json"},
            )
        uploaded.append(metadata_path)

        client.table(TABLE).insert({
            "id": model_id,
            "name": name,
            "target": metadata["target"],
            "model_path": model_path,
            "metadata_path": metadata_path,
            "meta": metadata,
        }).execute()
    except Exception as exc:
        if uploaded:
            try:
                storage.remove(uploaded)
            except Exception:
                pass
        if isinstance(exc, ModelStoreError):
            raise
        raise ModelStoreError(f"Could not publish the trained model to Supabase: {exc}") from exc
    return model_id


def load_shared_model(model_id: str):
    """Download and load a model registered in Supabase."""
    try:
        client = supabase_client()
        response = (
            client.table(TABLE)
            .select("model_path,metadata_path")
            .eq("id", model_id)
            .limit(1)
            .execute()
        )
        rows = response.data or []
        if not rows:
            raise ModelStoreError("This shared model is no longer in the catalog.")
        row = rows[0]
        storage = client.storage.from_(BUCKET)
        model_bytes = storage.download(row["model_path"])
        metadata_bytes = storage.download(row["metadata_path"])
        model = joblib.load(io.BytesIO(model_bytes))
        meta = json.loads(metadata_bytes.decode("utf-8"))
    except Exception as exc:
        if isinstance(exc, ModelStoreError):
            raise
        raise ModelStoreError(f"Could not load the selected shared model: {exc}") from exc

    saved = meta.get("versions", {}).get("scikit-learn")
    if saved and saved != sklearn.__version__:
        warnings.warn(f"Model saved with scikit-learn {saved}, current version is {sklearn.__version__}.")
    return model, meta

"""In-memory S3, MLflow client and a mocked Kubernetes API, shared by the deploy and monitor tests."""
import io
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "monitor"), str(ROOT / "vresizer")]
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.setdefault("AWS_ACCESS_KEY_ID", "x")
os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "x")


class FakeS3:
    class exceptions:
        class NoSuchKey(Exception):
            pass

    def __init__(self):
        self.objects = {}

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        return {"Body": io.BytesIO(self.objects[Bucket, Key])}

    def put_object(self, Bucket, Key, Body):
        self.objects[Bucket, Key] = Body

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)

    def get_paginator(self, _):
        fake = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k} for b, k in fake.objects if b == Bucket and k.startswith(Prefix)]}

        return Paginator()


@pytest.fixture
def s3():
    return FakeS3()


class FakeMlflow:
    """In-memory MlflowClient: the registry and run calls registry.py makes, with the error codes and
    messages of the real server (docs/spikes.md ML0.2). Set .down to make every call fail like an outage."""

    def __init__(self):
        self.models = {}  # name -> {"versions": {v: ns}, "aliases": {alias: v}}
        self.experiments = {}  # name -> id
        self.runs = {}  # run_id -> {"experiment_id", "name", "tags", "metrics", "status"}
        self.down = False

    def _check(self):
        from mlflow.exceptions import MlflowException
        if self.down:
            raise MlflowException("API request to http://mlflow:5000 failed with exception ConnectionError")

    @staticmethod
    def _err(msg, code):
        from mlflow.exceptions import MlflowException
        from mlflow.protos import databricks_pb2
        return MlflowException(msg, error_code=getattr(databricks_pb2, code))

    def _model(self, name):
        if name not in self.models:
            raise self._err(f"Registered Model with name={name} not found", "RESOURCE_DOES_NOT_EXIST")
        return self.models[name]

    def create_registered_model(self, name, description=None):
        self._check()
        if name in self.models:
            raise self._err(f"Registered Model (name={name}) already exists.", "RESOURCE_ALREADY_EXISTS")
        self.models[name] = {"versions": {}, "aliases": {}}

    def create_model_version(self, name, source, run_id=None, tags=None, await_creation_for=0):
        from types import SimpleNamespace
        self._check()
        m = self._model(name)
        v = str(len(m["versions"]) + 1)
        m["versions"][v] = SimpleNamespace(name=name, version=v, source=source, run_id=run_id, tags=dict(tags or {}))
        return m["versions"][v]

    def get_model_version_by_alias(self, name, alias):
        self._check()
        m = self._model(name)
        if alias not in m["aliases"]:
            raise self._err(f"Registered model alias {alias} not found.", "INVALID_PARAMETER_VALUE")
        return m["versions"][m["aliases"][alias]]

    def set_registered_model_alias(self, name, alias, version):
        self._check()
        self._model(name)["aliases"][alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self._check()
        self._model(name)["aliases"].pop(alias, None)

    def set_model_version_tag(self, name, version, key, value):
        self._check()
        self._model(name)["versions"][str(version)].tags[key] = value

    def get_experiment_by_name(self, name):
        from types import SimpleNamespace
        self._check()
        return SimpleNamespace(experiment_id=self.experiments[name]) if name in self.experiments else None

    def create_experiment(self, name):
        self._check()
        self.experiments[name] = str(len(self.experiments) + 1)
        return self.experiments[name]

    def create_run(self, experiment_id, run_name=None, tags=None):
        from types import SimpleNamespace
        self._check()
        run_id = f"r{len(self.runs) + 1}"
        self.runs[run_id] = {"experiment_id": experiment_id, "name": run_name, "tags": dict(tags or {}),
                             "metrics": {}, "status": "RUNNING"}
        return SimpleNamespace(info=SimpleNamespace(run_id=run_id))

    def log_batch(self, run_id, metrics=(), params=(), tags=()):
        self._check()
        self.runs[run_id]["metrics"].update({m.key: m.value for m in metrics})
        self.runs[run_id]["tags"].update({t.key: t.value for t in tags})

    def set_terminated(self, run_id, status="FINISHED"):
        self._check()
        self.runs[run_id]["status"] = status

    # helpers for the tests
    def alias(self, alias, name=None):
        import registry
        v = self.models.get(name or registry.NAME, {}).get("aliases", {}).get(alias)
        return self.models[name or registry.NAME]["versions"][v] if v else None


@pytest.fixture
def mlf(monkeypatch):
    import registry
    fake = FakeMlflow()
    monkeypatch.setattr(registry, "client", lambda: fake)
    return fake


def make_run(run_id, exp="1"):
    """Stand-in for an mlflow Run as registry.register() reads it."""
    from types import SimpleNamespace
    return SimpleNamespace(info=SimpleNamespace(run_id=run_id, artifact_uri=f"s3://mlflow/{exp}/{run_id}/artifacts"))


def register(block, run_id=None, parent=None, acc=0.9):
    import registry
    return registry.register(make_run(run_id or f"run-{block}"), block, parent, static_test_accuracy=acc, seed=0)

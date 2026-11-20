"""Notebook helpers: write KFP components, then compile + upload + run in one call.

    from mlp_kfp import component, with_s3, publish

    @component
    def train(...): ...

    @dsl.pipeline(name="my-model")
    def my_pipeline(...): ...

    publish(my_pipeline, arguments={...})   # -> shows up under Pipelines and Runs in the KFP UI

Rules for this cluster (single-user KFP 2.18 on kind, see ../SETUP.md):
- Steps run in the step image (pandas, numpy, scikit-learn, minio, kfp, mlp_steps.s3 baked in).
  Need another library? Add it to the `step` group in ../pyproject.toml and rebuild the image
  (CONFIRM=1 PHASES="5_spark" ./setup.sh). Nothing is pip-installed at run time.
- Don't pass namespace= or pipeline_root=: runs go to the `kubeflow` namespace and artifacts to
  KFP's own store. That was what made the earlier Sample.ipynb submissions fail.
"""
import functools
import os
from datetime import datetime
from pathlib import Path

from kfp import Client, compiler, dsl, kubernetes

KFP_HOST = os.environ.get("KFP_HOST", "http://localhost:8095")
STEP_IMAGE = os.environ.get("STEP_IMAGE", "local-mlp/step:0.1.0")
S3_SECRET = "mlp-s3-env"
COMPILED_DIR = Path(__file__).resolve().parent / "compiled"

# @component == @dsl.component on the step image, with no run-time pip install.
component = functools.partial(dsl.component, base_image=STEP_IMAGE, install_kfp_package=False)


def with_s3(task):
    """Give a step S3_ENDPOINT and keys (needed for mlp_steps.s3 / s3://datasets, s3://artifacts)."""
    kubernetes.use_secret_as_env(task, secret_name=S3_SECRET, secret_key_to_env={
        k: k for k in ("S3_ENDPOINT", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")})
    return task


@functools.cache
def client() -> Client:
    return Client(host=KFP_HOST)


def _find_pipeline_id(c: Client, name: str):
    flt = '{"predicates":[{"key":"display_name","operation":"EQUALS","stringValue":"%s"}]}' % name
    found = c.list_pipelines(filter=flt, page_size=1).pipelines or []
    return found[0].pipeline_id if found else None


def _check_no_4byte_chars(package: Path):
    """KFP's API server talks to MySQL as utf8mb3, so 4-byte characters (most emoji) anywhere in the
    compiled pipeline -- including component source code -- fail with MySQL error 3988 on upload/run."""
    bad = []
    for n, line in enumerate(package.read_text(encoding="utf-8").splitlines(), 1):
        chars = sorted({ch for ch in line if ord(ch) > 0xFFFF})
        if chars:
            bad.append(f"  line {n}: {' '.join(chars)}  {line.strip()[:80]}")
    if bad:
        raise ValueError("Remove these characters (emoji) from your components/pipeline -- KFP's MySQL "
                         "can't store them (error 3988):\n" + "\n".join(bad[:10]))


def publish(pipeline_func, arguments: dict | None = None, run: bool = True,
            experiment: str = "notebooks", wait: bool | None = None, timeout: int = 1800):
    """Compile -> upload to KFP (new pipeline, or a new version if the name exists) -> optionally run.

    Returns a dict with pipeline_id, version_id, run_id (None if run=False) and UI links.
    wait=None follows MLP_PUBLISH_WAIT=1 (set by `setup.sh` phase 8 to smoke-test the notebook);
    when waiting, a run that does not SUCCEED raises RuntimeError.
    """
    if wait is None:
        wait = os.environ.get("MLP_PUBLISH_WAIT") == "1"
    c = client()
    name = pipeline_func.name
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    COMPILED_DIR.mkdir(exist_ok=True)
    package = COMPILED_DIR / f"{name}.yaml"
    compiler.Compiler().compile(pipeline_func, str(package))
    print(f"compiled  {package.relative_to(COMPILED_DIR.parent)}")
    _check_no_4byte_chars(package)

    pipeline_id = _find_pipeline_id(c, name)
    if pipeline_id is None:
        p = c.upload_pipeline(str(package), pipeline_name=name, description=pipeline_func.description)
        pipeline_id = p.pipeline_id
        version_id = c.list_pipeline_versions(pipeline_id, page_size=1).pipeline_versions[0].pipeline_version_id
        print(f"uploaded  new pipeline '{name}'")
    else:
        v = c.upload_pipeline_version(str(package), pipeline_version_name=f"{name}-{stamp}", pipeline_id=pipeline_id)
        version_id = v.pipeline_version_id
        print(f"uploaded  new version {name}-{stamp}")
    out = {"pipeline_id": pipeline_id, "version_id": version_id, "run_id": None,
           "pipeline_url": f"{KFP_HOST}/#/pipelines/details/{pipeline_id}/version/{version_id}"}
    print(f"pipeline  {out['pipeline_url']}")

    if run:
        exp = c.create_experiment(experiment)  # returns the existing one if the name is taken
        r = c.run_pipeline(experiment_id=exp.experiment_id, job_name=f"{name}-{stamp}",
                           pipeline_id=pipeline_id, version_id=version_id, params=arguments or {})
        out["run_id"] = r.run_id
        out["run_url"] = f"{KFP_HOST}/#/runs/details/{r.run_id}"
        print(f"run       {out['run_url']}")
        if wait:
            state = c.wait_for_run_completion(r.run_id, timeout=timeout).state
            out["state"] = state
            print(f"state     {state}")
            if state != "SUCCEEDED":
                raise RuntimeError(f"run {r.run_id} ended {state}: {out['run_url']}")
    return out

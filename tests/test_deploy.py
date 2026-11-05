"""Static checks of the Kubernetes manifests, so they don't drift from the code: every
kustomization resource exists, every REGAL container runs a real console script with
flags that script accepts, and the router discovers the Service each overlay defines."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).parents[1]
K8S = ROOT / "deploy" / "k8s"
OVERLAYS = ["mock", "gpu"]
SCRIPTS = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["scripts"]


def render(kdir: Path) -> list[dict]:
    """A minimal kustomize: resources (recursively), namespace, and image rewrites."""
    k = yaml.safe_load((kdir / "kustomization.yaml").read_text())
    docs: list[dict] = []
    for res in k.get("resources", []):
        path = kdir / res
        assert path.exists(), f"{kdir}: missing resource {res}"
        if path.is_dir():
            docs.extend(render(path))
        else:
            docs.extend(d for d in yaml.safe_load_all(path.read_text()) if d)
    for d in docs:
        if k.get("namespace") and d["kind"] != "Namespace":
            d["metadata"].setdefault("namespace", k["namespace"])
        for c in containers(d):
            for img in k.get("images", []):
                if c["image"] == img["name"]:
                    c["image"] = f"{img['newName']}:{img['newTag']}"
    return docs


def containers(doc: dict) -> list[dict]:
    spec = doc.get("spec", {}).get("template", {}).get("spec", {})
    return spec.get("initContainers", []) + spec.get("containers", [])


def help_text(script: str) -> str:
    module, _, func = SCRIPTS[script].partition(":")
    code = f"import sys; sys.argv = [{script!r}, '--help']; from {module} import {func}; {func}()"
    return subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT
    ).stdout


@pytest.mark.parametrize("overlay", OVERLAYS)
def test_overlay_renders_and_images_resolve(overlay):
    docs = render(K8S / "overlays" / overlay)
    kinds = {(d["kind"], d["metadata"]["name"]) for d in docs}
    assert {
        ("Deployment", "router"),
        ("DaemonSet", "regal-node"),
        ("Service", "inference"),
    } <= kinds
    for d in docs:
        if d["kind"] != "Namespace":
            assert d["metadata"].get("namespace") == "regal", d["metadata"]["name"]
        for c in containers(d):
            assert c["image"] != "regal", f"{d['metadata']['name']}: image not rewritten"


@pytest.mark.parametrize("overlay", OVERLAYS)
def test_router_discovers_the_inference_service(overlay):
    docs = render(K8S / "overlays" / overlay)
    (svc,) = [d for d in docs if d["kind"] == "Service" and d["metadata"]["name"] == "inference"]
    assert svc["spec"]["clusterIP"] == "None"  # headless: one A record per ready pod
    port = svc["spec"]["ports"][0]["port"]
    (router,) = [d for d in docs if d["metadata"]["name"] == "router" and d["kind"] == "Deployment"]
    (arg,) = [a for a in containers(router)[0]["args"] if a.startswith("--discover=")]
    assert arg == f"--discover=dns://inference.regal.svc.cluster.local:{port}"
    # The workers the Service selects listen on its target port.
    workers = [d for d in docs if d["metadata"]["name"] == "inference" and d["kind"] != "Service"]
    assert workers and all(
        any(p["name"] == "http" and p["containerPort"] == port for p in c["ports"])
        for w in workers
        for c in containers(w)
    )


def test_regal_commands_and_flags_exist():
    checked = 0
    for overlay in OVERLAYS:
        for d in render(K8S / "overlays" / overlay):
            for c in containers(d):
                cmd = (c.get("command") or [None])[0]
                if cmd not in SCRIPTS:
                    continue
                text = help_text(cmd)
                assert "usage:" in text, f"{cmd} --help failed"
                for arg in c.get("args", []):
                    flag = re.match(r"(--[a-z0-9-]+)", arg)
                    known = flag and re.search(re.escape(flag.group(1)) + r"(?![\w-])", text)
                    assert known, f"{cmd}: unknown flag in {arg!r}"
                checked += 1
    assert checked >= 4  # router, node agent, collector, mock workers


def test_mock_script_is_in_the_image():
    (w,) = [d for d in render(K8S / "overlays" / "mock") if d["metadata"]["name"] == "inference"
            and d["kind"] == "Deployment"]  # fmt: skip
    (script,) = [a.split("=", 1)[1] for a in containers(w)[0]["args"] if a.startswith("--script=")]
    rel = Path(script).relative_to("/opt/regal")
    assert (ROOT / rel).exists()
    assert f"COPY {rel.parent}" in (ROOT / "deploy" / "Containerfile").read_text()

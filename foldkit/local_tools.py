"""Codex stdio MCP adapter on the Mac. The worker runs only inside the VM's actor sandbox."""
import base64
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

MAX_FILE = 16 * 1024 * 1024
TOOLS = {
    "practice": ("Run Bash in the persistent remote Train workspace. Each call starts a fresh shell. "
                 "Use Python, git, and the robot here. Timeout 600s.", "command"),
    "image": ("View a remote workspace PNG or JPEG.", "path"),
    "download": ("Copy one remote file into a new local read-only snapshot for offline analysis.", "path"),
    "upload": ("Copy a regular file from the local scratch workspace to the same relative path "
               "in remote work/ or scratch/. Existing destination is replaced.", "path"),
}


def ssh(cluster, tag, action):
    # Every remote shell word is operator-controlled. Model input travels over stdin.
    if not re.fullmatch(r"run-\d{8}T\d{6}Z-[0-9a-f]{6}", tag) or cluster != "laundry-practice":
        raise ValueError("invalid remote job")
    folder = f'laundry-work/results/{tag}'
    command = {
        "run": f"bash {folder}/actor-command",
        "pulse": f"test -f {folder}/actor-command && touch {folder}/pulse",
        "finish": f"test -d {folder} && touch {folder}/finish",
    }[action]
    return ["ssh", "-T", "-oBatchMode=yes", "-oForwardAgent=no", "-oClearAllForwardings=yes",
            "-oConnectTimeout=10", "-oServerAliveInterval=10", "-oServerAliveCountMax=3",
            cluster, command]


def regular_file(root, name):
    """Open relative to a trusted directory, rejecting symlinks including parent components."""
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or not path.name:
        raise ValueError("expected a relative path")
    import stat
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for part in path.parts:
            child = os.open(part, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
            os.close(fd)
            fd = child
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("regular files only")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(MAX_FILE+1)
        if len(data) > MAX_FILE:
            raise ValueError("file exceeds 16 MiB")
        return base64.b64encode(data).decode()
    finally:
        os.close(fd)


def worker(request, root):
    name, arg = request["name"], request["arg"]
    if name == "practice":
        with tempfile.TemporaryFile() as log:
            result = subprocess.run(["bash", "-c", arg], cwd=root, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=600)
            size = log.tell()
            log.seek(max(0, size-60000))
            prefix = "[tail only]\n" if size > 60000 else ""
            return {"text": prefix + log.read().decode(errors="replace"), "code": result.returncode}
    if name == "upload":
        path = (root / arg).resolve()
        if not any(path.is_relative_to(root / d) for d in ("work", "scratch")) or ".git" in path.parts:
            raise ValueError("upload only to work/ or scratch/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(request["data"], validate=True))
        return {"text": f"Uploaded {arg}"}
    return {"data": regular_file(root, arg)}


def call(params, command, workspace):
    name = params["name"]
    arg = params["arguments"][TOOLS[name][1]]
    if not isinstance(arg, str):
        raise ValueError("expected string")
    request = dict(name=name, arg=arg)
    if name == "upload":
        request["data"] = regular_file(workspace, arg)
    response = subprocess.run(command, input=json.dumps(request), capture_output=True,
                              text=True, timeout=640)
    if response.returncode:
        raise RuntimeError(f"Train worker exited {response.returncode}: {response.stderr[-1000:]}")
    result = json.loads(response.stdout)
    if "error" in result:
        raise RuntimeError(result["error"])
    if name == "image":
        raw = base64.b64decode(result["data"], validate=True)
        mime = "image/png" if raw.startswith(b"\x89PNG") else "image/jpeg"
        if mime == "image/jpeg" and not raw.startswith(b"\xff\xd8"):
            raise ValueError("expected PNG or JPEG")
        return {"content": [dict(type="image", mimeType=mime, data=result["data"])]}
    if name == "download":
        # The parent is outside the writable workspace. Never overwrite an agent-selected local path.
        folder = Path(tempfile.mkdtemp(dir=workspace.parent / "snapshots"))
        path = folder / Path(arg).name
        path.write_bytes(base64.b64decode(result["data"], validate=True))
        result = {"text": str(path)}
    code = result.get("code", 0)
    return {"content": [dict(type="text", text=f"exit {code}\n" + result["text"])], "isError": code != 0}


def serve(command, workspace):
    for line in sys.stdin:
        req = json.loads(line)
        if "id" not in req:
            continue
        reply = {"jsonrpc": "2.0", "id": req["id"]}
        method = req["method"]
        if method == "initialize":
            reply["result"] = dict(protocolVersion=req["params"]["protocolVersion"],
                                   capabilities={"tools": {}}, serverInfo=dict(name="fold", version="1"))
        elif method == "ping":
            reply["result"] = {}
        elif method == "tools/list":
            reply["result"] = {"tools": [
                dict(name=name, description=desc, inputSchema=dict(type="object",
                     properties={key: {"type": "string"}}, required=[key], additionalProperties=False))
                for name, (desc, key) in TOOLS.items()]}
        elif method == "tools/call":
            try:
                reply["result"] = call(req["params"], command, workspace)
            except Exception as exc:
                reply["result"] = {"isError": True, "content": [dict(type="text", text=str(exc))]}
        else:
            reply["error"] = {"code": -32601, "message": "method not found"}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["worker"]:
        try:
            print(json.dumps(worker(json.load(sys.stdin), Path.cwd())))
        except Exception as exc:
            print(json.dumps({"error": str(exc)}))
    else:
        _, cluster, tag, workspace = sys.argv
        serve(ssh(cluster, tag, "run"), Path(workspace))

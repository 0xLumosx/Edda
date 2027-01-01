"""Install a per-node reverse SSH forward on the Edda control Mac."""
import argparse
import os
import pathlib
import plistlib
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("node")
    parser.add_argument("host")
    parser.add_argument("--user", default="root")
    parser.add_argument("--ssh-port", type=int, required=True)
    parser.add_argument("--remote-port", type=int, default=13880)
    parser.add_argument("--control-port", type=int, default=3880)
    args = parser.parse_args()
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", s) for s in
               (args.node, args.host, args.user)):
        parser.error("Invalid node, host or user")
    if not all(1 <= p <= 65535 for p in (args.ssh_port, args.remote_port, args.control_port)):
        parser.error("Invalid port")
    home = pathlib.Path.home()
    directory = home / ".edda-bridges" / args.node
    identity = directory / "id_ed25519"
    hosts = directory / "known_hosts"
    if not identity.is_file() or not hosts.is_file():
        parser.error("Install a dedicated forwarding key and verified host key first")
    label = "com.edda.bridge." + args.node
    spec = {
        "Label": label,
        "ProgramArguments": [
            "/usr/bin/ssh", "-F", "/dev/null", "-NT", "-p", str(args.ssh_port),
            "-i", str(identity), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
            "-o", "ExitOnForwardFailure=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "UpdateHostKeys=no", "-o", "UserKnownHostsFile=" + str(hosts),
            "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=3", "-R",
            f"127.0.0.1:{args.remote_port}:127.0.0.1:{args.control_port}",
            f"{args.user}@{args.host}",
        ],
        "KeepAlive": True,
        "ThrottleInterval": 30,
        "StandardErrorPath": str(directory / "bridge.log"),
    }
    dest = home / "Library" / "LaunchAgents" / (label + ".plist")
    os.umask(0o077)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as out:
        plistlib.dump(spec, out)
    subprocess.run(["launchctl", "bootstrap", f"gui/{os.getuid()}", str(dest)], check=True)
    print(label)


if __name__ == "__main__":
    main()

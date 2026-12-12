"""Expose a WSL loopback gRPC port via Windows OpenSSH's existing authentication."""

import argparse
from contextlib import suppress
import shutil
import socket
from socketserver import BaseRequestHandler, ThreadingTCPServer
import subprocess
from threading import BoundedSemaphore, Thread


class Relay(BaseRequestHandler):
    def handle(self):
        if not self.server.slots.acquire(blocking=False):
            return
        try:
            self.relay()
        finally:
            self.server.slots.release()

    def relay(self):
        with subprocess.Popen(self.server.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              bufsize=0) as ssh:
            def upstream():
                with self.request.makefile("rb", buffering=0) as source, ssh.stdin:
                    with suppress(OSError, ValueError):
                        shutil.copyfileobj(source, ssh.stdin)

            writer = Thread(target=upstream, daemon=True)
            writer.start()
            try:
                for chunk in iter(lambda: ssh.stdout.read(65536), b""):
                    self.request.sendall(chunk)
            except OSError:
                pass
            finally:
                with suppress(OSError):
                    self.request.shutdown(socket.SHUT_RDWR)
                if ssh.poll() is None:
                    ssh.terminate()
                writer.join(timeout=5)


class Bridge(ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh-target", required=True)
    parser.add_argument("--ssh-executable", default="ssh.exe")
    parser.add_argument("--local-port", type=int, default=8746)
    parser.add_argument("--remote-port", type=int, default=8746)
    args = parser.parse_args()
    if args.ssh_target.startswith("-") or not 1 <= args.remote_port <= 65535:
        parser.error("Expected an SSH target and a valid remote port")
    with Bridge(("127.0.0.1", args.local_port), Relay) as bridge:
        bridge.slots = BoundedSemaphore(8)
        bridge.command = [args.ssh_executable, "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                          "-W", f"127.0.0.1:{args.remote_port}", args.ssh_target]
        print(f"gRPC tunnel listening on loopback port {bridge.server_address[1]}", flush=True)
        bridge.serve_forever()


if __name__ == "__main__":
    main()

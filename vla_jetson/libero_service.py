"""Loopback HTTP inference service for a single synchronous LIBERO worker."""

import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import logging

from .libero_wire import Backend, MAX_REQUEST, Observation, decompress_payload, json_bytes


class PolicyServer(HTTPServer):
    def __init__(self, port: int, backend: Backend):
        self.backend = backend
        super().__init__(("127.0.0.1", port), PolicyHandler)


class PolicyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True

    def setup(self):
        super().setup()
        self.connection.settimeout(60)

    def _reply(self, status, result):
        content = json_bytes(result)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.path == "/v1/health":
            self._reply(200, self.server.backend.health())
        else:
            self._reply(404, {"error": "Unknown route"})

    def do_POST(self):
        try:
            headers = self.headers.get_all("Content-Length", [])
            if len(headers) != 1 or self.headers.get("Transfer-Encoding"):
                raise ValueError("Expected a single Content-Length")
            length = int(headers[0])
            if self.path == "/v1/predict":
                if not 0 < length <= MAX_REQUEST or self.headers.get_content_type() != "application/octet-stream":
                    raise ValueError("Invalid prediction body")
                encoding = self.headers.get("Content-Encoding")
                body = self.rfile.read(length)
                if len(body) != length or encoding not in (None, "deflate"):
                    raise ValueError("Invalid request length or content encoding")
                obs = Observation.decode(decompress_payload(body) if encoding else body)
                result = self.server.backend.predict(obs)
            elif self.path == "/v1/start" and length == 0:
                result = self.server.backend.start_episode()
            elif self.path == "/v1/stop" and length == 0:
                result = self.server.backend.stop_episode()
            else:
                raise ValueError("Invalid route or body")
        except (ValueError, TypeError, UnicodeError, OverflowError) as exc:
            self.close_connection = True
            self._reply(400, {"error": str(exc)})
        except Exception:
            logging.exception("Prediction or telemetry failed")
            self.close_connection = True
            self._reply(500, {"error": "Policy backend failed. See the service log."})
        else:
            self._reply(200, result)


def main():
    from .libero_policy import FP16Policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8745)
    runtime = parser.add_mutually_exclusive_group()
    runtime.add_argument("--engines", type=Path, help="Phase 6 TensorRT engine manifest")
    runtime.add_argument("--static-flow", action="store_true", help="Use the fixed PyTorch flow without engines")
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--cuda-graph-expert", action="store_true")
    args = parser.parse_args()
    if args.cuda_graph_expert and not args.engines:
        parser.error("Expert graph capture requires a TensorRT manifest")
    backend = FP16Policy(args.assets, tegrastats=True, denoising_steps=args.denoising_steps)
    if args.engines:
        from .libero_trt import install

        install(backend, args.engines, graph_expert=args.cuda_graph_expert)
    elif args.static_flow:
        from .libero_trt import Flow

        backend.policy.model.sample_actions = Flow(backend.policy)
        backend.metadata["runtime"] = "torch-static"
    with PolicyServer(args.port, backend) as service:
        print(f"Ready on loopback port {service.server_port}", flush=True)
        service.serve_forever()


if __name__ == "__main__":
    main()

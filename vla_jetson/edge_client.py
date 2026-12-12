"""gRPC implementation of the Phase 5 LIBERO rollout backend."""

import json
from time import perf_counter_ns

import grpc

from . import edge_pb2 as pb, edge_pb2_grpc as rpc
from .edge_backend import observation_proto, prediction_dict
from .edge_service import GRPC_OPTIONS


class PendingPrediction:
    def __init__(self, future, began, observation):
        self.future, self.began, self.observation = future, began, observation
        self.future.add_done_callback(self._complete)

    def _complete(self, future):
        self.finished = perf_counter_ns()

    def result(self):
        reply = self.future.result()
        # A result waiter may wake before the callback runs.
        ended = getattr(self, "finished", perf_counter_ns())
        result = prediction_dict(reply, self.observation)
        return result | {"rtt_ms": (ended - self.began) / 1e6}


class EdgeClient:
    def __init__(self, address, *, timeout=50):
        self.channel = grpc.insecure_channel(address, options=GRPC_OPTIONS)
        self.stub = rpc.EdgeStub(self.channel)
        self.timeout = timeout
        self.episode = pb.Episode()
        self.sequence = 0

    def status(self):
        return self.stub.Health(pb.Empty(), timeout=5)

    def health(self):
        status = self.status()
        if not status.ready:
            raise RuntimeError("Edge service has no loaded model")
        return json.loads(status.identity_json) | {"edge_backend": status.backend,
                                                  "edge_model_version": status.model_version,
                                                  "edge_profile": pb.Profile.Name(status.profile).lower()}

    def select(self, profile):
        return self.stub.SelectProfile(pb.SelectRequest(profile=profile), timeout=160)

    def start_episode(self):
        if self.episode.id:
            raise RuntimeError("This client already owns an episode")
        self.episode = self.stub.StartEpisode(pb.Empty(), timeout=self.timeout)
        self.sequence = 0
        return {"monitoring": True}

    def predict_async(self, observation):
        began = perf_counter_ns()
        self.sequence += 1
        request = observation_proto(observation, self.episode.id, self.sequence if self.episode.id else 0)
        return PendingPrediction(self.stub.Predict.future(request, timeout=self.timeout), began, observation)

    def predict(self, observation):
        return self.predict_async(observation).result()

    def stop_episode(self):
        reply = self.stub.StopEpisode(self.episode, timeout=self.timeout)
        self.episode = pb.Episode()
        return json.loads(reply.json)

    def close(self):
        self.channel.close()


def main():
    import argparse
    from google.protobuf.json_format import MessageToDict

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8746)
    parser.add_argument("command", choices=("health", "speed", "memory", "unload", "metrics"))
    args = parser.parse_args()
    client = EdgeClient(f"127.0.0.1:{args.port}")
    try:
        if args.command == "health":
            reply = client.status()
        elif args.command == "metrics":
            reply = client.stub.Metrics(pb.Empty(), timeout=5)
        else:
            reply = client.select({"speed": pb.SPEED, "memory": pb.MEMORY, "unload": pb.UNLOADED}[args.command])
        data = MessageToDict(reply, preserving_proto_field_name=True)
        for field in ("identity_json", "latest_episode_json"):
            if field in data:
                data[field] = json.loads(getattr(reply, field))
        print(json.dumps(data, indent=2))
    finally:
        client.close()


if __name__ == "__main__":
    main()

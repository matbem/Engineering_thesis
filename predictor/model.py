"""KServe custom predictor: ONNX Runtime on CPU. Expects raw 64x64x3 pixels (0-255)."""
import argparse
import os

import numpy as np
import onnxruntime as ort
from kserve import Model, ModelServer


class EuroSATModel(Model):
    def __init__(self, name: str, model_dir: str):
        super().__init__(name)
        self.model_dir = model_dir
        self.load()

    def load(self):
        # ORT defaults to one thread per *host* core; under a 1-CPU cgroup limit that means
        # CFS throttling and 10x slower predict(). Match the pod CPU limit instead.
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(os.getenv("ORT_THREADS", "1"))
        opts.inter_op_num_threads = 1
        # /mnt/models is filled by KServe's storage-initializer from storageUri
        self.sess = ort.InferenceSession(f"{self.model_dir}/model.onnx", sess_options=opts,
                                         providers=["CPUExecutionProvider"])
        self.ready = True

    def predict(self, payload, headers=None, response_headers=None):
        x = np.asarray(payload["instances"], dtype=np.float32)  # (N, 64, 64, 3)
        logits = self.sess.run(None, {"images": x})[0]
        z = logits - logits.max(axis=1, keepdims=True)  # stable softmax
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        return {"predictions": p.argmax(1).tolist(), "confidence": p.max(1).round(6).tolist()}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", default="eurosat")
    p.add_argument("--model_dir", default="/mnt/models")
    args, _ = p.parse_known_args()
    ModelServer().start([EuroSATModel(args.model_name, args.model_dir)])

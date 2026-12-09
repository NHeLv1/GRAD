"""Local GenEval inference endpoint; JSON transport uses the original JPEGs."""
import base64
import io

from flask import Flask, jsonify, request
from PIL import Image


def create_app(inference_fn=None):
    if inference_fn is None:
        from reward_server.gen_eval import load_geneval
        inference_fn = load_geneval()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024

    @app.post("/")
    def inference():
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify(error="Expected a JSON object"), 400
        images, metadata = data.get("images"), data.get("meta_datas")
        if (not isinstance(images, list) or not isinstance(metadata, list)
                or len(images) != len(metadata) or not 1 <= len(images) <= 64):
            return jsonify(error="Expected 1–64 images and matching metadata"), 400
        try:
            decoded = []
            for encoded in images:
                with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True)),
                                formats=["JPEG"]) as image:
                    decoded.append(image.convert("RGB"))
        except (ValueError, TypeError, OSError):
            return jsonify(error="Invalid JPEG data"), 400
        scores, rewards, strict, grouped, grouped_strict = inference_fn(
            decoded, metadata, bool(data.get("only_strict", True)))
        return jsonify(scores=list(map(float, scores)), rewards=list(map(float, rewards)),
                       strict_rewards=list(map(float, strict)),
                       group_rewards={k: list(map(float, v)) for k, v in grouped.items()},
                       group_strict_rewards={k: list(map(float, v)) for k, v in grouped_strict.items()})

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=18085)

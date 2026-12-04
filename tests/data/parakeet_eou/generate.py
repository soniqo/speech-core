"""Generate the small ONNX graphs used by the Parakeet-EOU streaming test."""

import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parent
FLOAT = TensorProto.FLOAT
INT = TensorProto.INT64
input_output = helper.make_tensor_value_info
node = helper.make_node


def integers(name, values):
    return helper.make_tensor(name, INT, [len(values)], values)


def save(name, nodes, inputs, outputs, constants):
    graph = helper.make_graph(nodes, name, inputs, outputs, constants)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, ROOT / f"{name}.onnx")


def encoder():
    # Emit two committed frame indices and one lookahead index per window.
    # Reuse the scalar cache length to advance the indices across windows.
    cache_shape = [1, 1, 1, 1]
    save("encoder", [
        node("Add", ["offset", "frames"], ["indices"]),
        node("Min", ["indices", "last_index"], ["limited_indices"]),
        node("Cast", ["limited_indices"], ["float_indices"], to=FLOAT),
        node("Reshape", ["float_indices", "encoded_shape"], ["encoded"]),
        node("Identity", ["pre_cache"], ["next_pre_cache"]),
        node("Identity", ["channel_cache"], ["next_channel_cache"]),
        node("Identity", ["time_cache"], ["next_time_cache"]),
        node("Add", ["offset", "stride"], ["next_offset"]),
    ], [
        input_output("mel", FLOAT, [1, 4, 4]),
        input_output("mel_length", INT, [1]),
        input_output("pre_cache", FLOAT, [1, 4, 1]),
        input_output("channel_cache", FLOAT, cache_shape),
        input_output("time_cache", FLOAT, cache_shape),
        input_output("offset", INT, [1]),
    ], [
        input_output("encoded", FLOAT, [1, 3, 1]),
        input_output("encoded_length", INT, [1]),
        input_output("next_pre_cache", FLOAT, [1, 4, 1]),
        input_output("next_channel_cache", FLOAT, cache_shape),
        input_output("next_time_cache", FLOAT, cache_shape),
        input_output("next_offset", INT, [1]),
    ], [
        integers("encoded_shape", [1, 3, 1]),
        integers("encoded_length", [3]),
        integers("frames", [0, 1, 2]),
        integers("last_index", [4]),
        integers("stride", [2]),
    ])


def decoder():
    # Use the last fed token as the predictor state.
    state_shape = [1, 1, 1]
    save("decoder", [
        node("Cast", ["token"], ["float_token"], to=FLOAT),
        node("Reshape", ["float_token", "state_shape"], ["prediction"]),
        node("Identity", ["h"], ["next_h"]),
        node("Identity", ["c"], ["next_c"]),
    ], [
        input_output("token", INT, [1, 1]),
        input_output("h", FLOAT, state_shape),
        input_output("c", FLOAT, state_shape),
    ], [
        input_output("prediction", FLOAT, state_shape),
        input_output("next_h", FLOAT, state_shape),
        input_output("next_c", FLOAT, state_shape),
    ], [integers("state_shape", state_shape)])


def joint():
    stop, never_mind, eou, blank = range(4)
    # Frame 0 emits "stop" from the priming blank. Frame 1 emits EOU.
    # Frame 3 emits "never mind" if the predictor still holds "stop".
    emissions = {(0, blank): stop, (1, stop): eou, (3, stop): never_mind}
    logits = [
        15.0 if choice == emissions.get((frame, previous), blank) else -15.0
        for frame in range(5) for previous in range(4) for choice in range(4)
    ]
    save("joint", [
        node("Cast", ["frame"], ["frame_int"], to=INT),
        node("Cast", ["prediction"], ["prediction_int"], to=INT),
        node("Reshape", ["frame_int", "scalar"], ["frame_index"]),
        node("Reshape", ["prediction_int", "scalar"], ["previous_token"]),
        node("Gather", ["table", "frame_index"], ["frame_logits"]),
        node("Gather", ["frame_logits", "previous_token"], ["token_logits"]),
        node("Reshape", ["token_logits", "logits_shape"], ["logits"]),
    ], [
        input_output("frame", FLOAT, [1, 1, 1]),
        input_output("prediction", FLOAT, [1, 1, 1]),
    ], [input_output("logits", FLOAT, [1, 1, 4])], [
        integers("scalar", []),
        integers("logits_shape", [1, 1, 4]),
        helper.make_tensor("table", FLOAT, [5, 4, 4], logits),
    ])


if __name__ == "__main__":
    encoder()
    decoder()
    joint()
    config = {
        "numMelBins": 4,
        "decoderHidden": 1,
        "decoderLayers": 1,
        "subsamplingFactor": 1,
        "eouTokenId": 2,
        "streaming": {"outputFrames": 2},
    }
    (ROOT / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    vocab = {0: "stop", 1: " never mind", 2: "<EOU>"}
    (ROOT / "vocab.json").write_text(json.dumps(vocab, indent=2) + "\n", encoding="utf-8")

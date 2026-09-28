"""Derive batch-capable copies of Baberu's published ONNX graphs, so the server can read a whole page of line
crops per GPU call instead of one crop (and one token) at a time.

Same weights, same operators; only what pins the batch to 1 changes:
  - Reshape targets: the exporter baked batch=1 into them. A leading 1 becomes -1 (the batch is worked out
    from the element count) or 0 (copied from the input) where the target already has its -1.
  - the vision graph's CLS token, a [1, 1, 768] constant concatenated in front of the patches, is broadcast
    to the batch first.
  - the int8 decoders: DynamicQuantizeLinear picks one scale for a whole activation tensor, so batched, each
    line's precision would depend on the other lines in its batch. Each int8 MatMul becomes a float MatMul
    against the same weights dequantized, which reads a line the same way whatever it is batched with.
  - prefill only returns the last position's logits: [batch, 257, 14630] floats would be read for one row.

Needs the `onnx` package. Written once, next to the downloaded graphs, in onnx/batched/, and only kept if the
copies pass a self-test (batch of 2 against each row alone); otherwise the server reads one line at a time.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

# bump when the rewrite changes, so existing installs regenerate their copies
VERSION = "1"
FILES = ("decoder_prefill.onnx", "decoder_step.onnx")


def batched_dir(onnx_dir: Path) -> Path:
    return onnx_dir / "batched"


def _stamp(vision_name: str) -> str:
    return f"{VERSION} {vision_name}"


def is_prepared(onnx_dir: Path, vision_name: str) -> bool:
    out = batched_dir(onnx_dir)
    stamp = out / "version.txt"
    return (stamp.is_file() and _stamp(vision_name) in stamp.read_text().splitlines()
            and all((out / name).is_file() for name in (*FILES, vision_name)))


def failed_before(onnx_dir: Path, vision_name: str) -> bool:
    """This rewrite already failed its self-test for these graphs: don't redo it at every start."""
    failed = batched_dir(onnx_dir) / "failed.txt"
    return failed.is_file() and _stamp(vision_name) in failed.read_text().splitlines()


def prepare(onnx_dir: Path, vision_name: str) -> None:
    """Write onnx/batched/{vision, decoder_prefill, decoder_step}.onnx. Raises if the rewrite or its self-test fails."""
    out = batched_dir(onnx_dir)
    out.mkdir(exist_ok=True)
    stamp = out / "version.txt"
    # other vision encoders prepared by this same VERSION stay valid (the decoders come out identical)
    kept = [line for line in (stamp.read_text().splitlines() if stamp.is_file() else [])
            if line.startswith(VERSION + " ") and line != _stamp(vision_name)]
    stamp.write_text("".join(f"{line}\n" for line in kept))
    jobs = [
        (onnx_dir / "decoder_step_int8.onnx", out / "decoder_step.onnx", dict(dequantize=True)),
        (onnx_dir / "decoder_prefill_int8.onnx", out / "decoder_prefill.onnx",
         dict(dequantize=True, last_logits_only=True)),
        (onnx_dir / vision_name, out / vision_name, {}),
    ]
    try:
        for src, dst, options in jobs:
            _rewrite(src, dst, **options)
        _self_test(onnx_dir, out, vision_name)
    except Exception:
        (out / vision_name).unlink(missing_ok=True)
        with (out / "failed.txt").open("a") as failed:
            failed.write(f"{_stamp(vision_name)}\n")
        raise
    with stamp.open("a") as file:
        file.write(f"{_stamp(vision_name)}\n")


def _self_test(onnx_dir: Path, out: Path, vision_name: str) -> None:
    """On the CPU: every graph runs at batch 2, and each row matches the same input run alone (the rewrite
    must not mix lines), and the vision encoder still matches the published one."""
    import onnxruntime as ort

    def session(path: Path) -> ort.InferenceSession:
        return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def check(name: str, batched: list, rows: list[list], tolerance: float) -> None:
        for index, row in enumerate(rows):
            for got, want in zip(batched, row):
                if got.shape[1:] != want.shape[1:] or not np.allclose(got[index], want[0], atol=tolerance):
                    raise ValueError(f"batched {name} disagrees with batch 1 on row {index}")

    pixels = np.random.default_rng(0).standard_normal((2, 3, 224, 224)).astype(np.float32)
    vision = session(out / vision_name)
    embeds = vision.run(None, {"pixel_values": pixels})
    check("vision", embeds, [vision.run(None, {"pixel_values": pixels[i:i + 1]}) for i in range(2)], 1e-3)
    original = session(onnx_dir / vision_name)
    check("vision (against the published graph)", embeds,
          [original.run(None, {"pixel_values": pixels[i:i + 1]}) for i in range(2)], 5e-2)

    prefill = session(out / "decoder_prefill.onnx")
    feed = lambda e: {"vision_embeds": e, "input_ids": np.ones((len(e), 1), np.int64)}
    first = prefill.run(None, feed(embeds[0]))
    check("prefill", first, [prefill.run(None, feed(embeds[0][i:i + 1])) for i in range(2)], 1e-3)

    step = session(out / "decoder_step.onnx")
    names = [value.name for value in step.get_inputs()][2:]
    position = embeds[0].shape[1] + 1

    def step_feed(rows: slice) -> dict:
        return {"input_ids": np.full((2, 1), 5, np.int64)[rows],
                "position_ids": np.full((2, 1), position, np.int64)[rows],
                **{name: tensor[rows] for name, tensor in zip(names, first[1:])}}
    check("step", step.run(None, step_feed(slice(0, 2))),
          [step.run(None, step_feed(slice(i, i + 1))) for i in range(2)], 1e-3)


def _rewrite(src: Path, dst: Path, dequantize: bool = False, last_logits_only: bool = False) -> None:
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(src))
    graph = model.graph
    inits = {init.name: init for init in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}

    for value in list(graph.input) + list(graph.output):
        dims = value.type.tensor_type.shape.dim
        if dims and dims[0].HasField("dim_value") and dims[0].dim_value == 1:
            dims[0].ClearField("dim_value")
            dims[0].dim_param = "batch"

    reshapes = 0
    for node in graph.node:
        if node.op_type != "Reshape":
            continue
        source = node.input[1]
        if source in inits:
            target = numpy_helper.to_array(inits[source])
        elif source in producers and producers[source].op_type == "Constant":
            target = numpy_helper.to_array(producers[source].attribute[0].t)
        else:
            continue  # already computed at run time
        shape = target.astype(np.int64).tolist()
        if shape[0] == 1 and len(shape) >= 3:
            # -1 is right whatever the input's layout (the [1, 1, 257, 257] mask comes out as 1); where the
            # target already has its -1, dim 0 of the input is the batch ([B, 768, 16, 16] -> [B, 768, -1])
            shape[0] = -1 if -1 not in shape else 0
        elif len(shape) == 2 and shape[0] in (256, 257) and -1 not in shape:
            shape[0] = -1  # the [257, 768] flatten in front of a Gemm: the batch folds into the rows
        else:
            continue
        name = f"{node.name or node.output[0]}__batch_shape"
        graph.initializer.append(numpy_helper.from_array(np.array(shape, np.int64), name))
        node.input[1] = name
        reshapes += 1

    for node in list(graph.node):
        if node.op_type != "Concat":
            continue
        for index, name in enumerate(node.input):
            if name in inits and len(inits[name].dims) == 3 and inits[name].dims[0] == 1:
                pixels = graph.input[0].name
                graph.initializer.append(
                    numpy_helper.from_array(np.array(list(inits[name].dims[1:]), np.int64), "cls__tail"))
                position = list(graph.node).index(node)
                for extra in reversed([
                    helper.make_node("Shape", [pixels], ["cls__batch"], start=0, end=1),
                    helper.make_node("Concat", ["cls__batch", "cls__tail"], ["cls__shape"], axis=0),
                    helper.make_node("Expand", [name, "cls__shape"], ["cls__batched"]),
                ]):
                    graph.node.insert(position, extra)
                node.input[index] = "cls__batched"

    if dequantize:
        _dequantize_matmuls(graph)

    if last_logits_only:
        inits = {init.name: init for init in graph.initializer}
        vocab = graph.output[0].type.tensor_type.shape.dim[2].dim_value
        lm_head = [node for node in graph.node if node.op_type == "MatMul" and node.input[1] in inits
                   and inits[node.input[1]].dims[-1] == vocab][-1]
        graph.initializer.extend([
            numpy_helper.from_array(np.array([-1], np.int64), "last__start"),
            numpy_helper.from_array(np.array([2 ** 62], np.int64), "last__end"),
            numpy_helper.from_array(np.array([1], np.int64), "last__axis"),
        ])
        cut = helper.make_node("Slice", [lm_head.input[0], "last__start", "last__end", "last__axis"], ["last__x"])
        lm_head.input[0] = "last__x"
        graph.node.insert(list(graph.node).index(lm_head), cut)
        dims = graph.output[0].type.tensor_type.shape.dim
        dims[1].ClearField("dim_param")
        dims[1].dim_value = 1

    del graph.value_info[:]  # stale shapes; ONNX Runtime infers its own
    tmp = dst.with_suffix(".tmp")
    onnx.save(model, str(tmp))
    tmp.replace(dst)
    logging.info("Baberu batching: %s -> %s (%d reshapes).", src.name, dst.name, reshapes)


def _dequantize_matmuls(graph) -> None:
    """MatMulInteger(DynamicQuantizeLinear(x), W) * (x_scale * w_scale)  ->  MatMul(x, (W - w_zero) * w_scale)."""
    from onnx import helper, numpy_helper

    inits = {init.name: init for init in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    consumers: dict[str, list] = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    for matmul in [node for node in graph.node if node.op_type == "MatMulInteger"]:
        quantize = producers[matmul.input[0]]
        cast = consumers[matmul.output[0]][0]
        rescale = consumers[cast.output[0]][0]
        if (quantize.op_type, cast.op_type, rescale.op_type) != ("DynamicQuantizeLinear", "Cast", "Mul"):
            raise ValueError(f"unexpected int8 MatMul pattern at {matmul.name}")
        scales = producers[next(name for name in rescale.input if name != cast.output[0])]
        weight_scale = next(name for name in scales.input if name in inits)
        weight = numpy_helper.to_array(inits[matmul.input[1]]).astype(np.float32)
        zero = 0.0
        if len(matmul.input) > 3 and matmul.input[3]:
            zero = numpy_helper.to_array(inits[matmul.input[3]]).astype(np.float32)
        weight = (weight - zero) * numpy_helper.to_array(inits[weight_scale]).astype(np.float32)
        name = matmul.input[1] + "__float"
        graph.initializer.append(numpy_helper.from_array(weight.astype(np.float32), name))
        graph.node.insert(list(graph.node).index(rescale),
                          helper.make_node("MatMul", [quantize.input[0], name], [rescale.output[0]], name=name))
        graph.node.remove(rescale)

    # drop what nothing reads any more: the quantize, cast and scale nodes, and the int8 weights
    outputs = {output.name for output in graph.output}
    while True:
        used = {name for node in graph.node for name in node.input} | outputs
        dead = [node for node in graph.node if not any(output in used for output in node.output)]
        if not dead:
            break
        for node in dead:
            graph.node.remove(node)
    used = {name for node in graph.node for name in node.input}
    for init in [init for init in graph.initializer if init.name not in used]:
        graph.initializer.remove(init)

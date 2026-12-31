"""Labelled PCM WAVE delivery without channel-specific gain or implicit remixes."""
import math
import struct
import wave

import wavcheck

# Speaker bit order and left/right preview contributions. Omit LFE.
_SQ = math.sqrt(.5)
SPEAKERS = {"FL": (1, 1, 0), "FR": (2, 0, 1), "FC": (4, _SQ, _SQ), "LFE": (8, 0, 0),
            "BL": (16, _SQ, 0), "BR": (32, 0, _SQ), "SL": (512, _SQ, 0), "SR": (1024, 0, _SQ)}
ACN = ["W", "Y", "Z", "X"]
PCM_GUID = bytes.fromhex("01000000 0000 1000 8000 00aa00389b71")


def layout(labels):
    if (not isinstance(labels, list) or not 2 <= len(labels) <= 8
            or any(not isinstance(v, str) for v in labels) or len(set(labels)) != len(labels)):
        raise ValueError("channel_map requires 2..8 unique channel labels")
    if set(labels) == set(ACN):
        return ACN
    if not set(labels) <= SPEAKERS.keys():
        raise ValueError("Use discrete FL FR FC LFE BL BR SL SR or all four ACN components W Y Z X")
    return [s for s in SPEAKERS if s in labels]


def directions(rows, yaw):
    """Clockwise world azimuth from forward. ACN components point left, up, front."""
    result = []
    for row in rows:
        if (not isinstance(row, list) or len(row) != 2 or any(type(v) not in (int, float)
                or not math.isfinite(v) for v in row) or abs(row[0]) > 360 or abs(row[1]) > 90):
            raise ValueError("Each direction needs [azimuth, elevation] degrees in ±360 and ±90")
        az, el = map(math.radians, (row[0] - yaw, row[1]))
        left = -math.sin(az) * math.cos(el)
        up, front = math.sin(el), math.cos(az) * math.cos(el)
        # Invert the SN3D vector before any mix. Azimuth is undefined at a pole.
        delta = math.remainder(math.atan2(-left, front) - az, 2 * math.pi)
        altitude = math.atan2(up, math.hypot(left, front))
        if (abs(math.hypot(left, up, front)-1) > 1e-12 or abs(altitude-el) > 1e-12
                or (abs(row[1]) < 90 and abs(delta) > 1e-12)):
            raise ValueError("Invalid first-order orientation or normalization")
        result.append([1, left, up, front])
    return result


def _chunk(tag, data):
    return struct.pack("<4sI", tag, len(data)) + data + b"\0" * (len(data) % 2)


def check_labels(path, labels):
    """Do not silently reinterpret explicit WAVE speaker masks as another layout."""
    with path.open("rb") as file:
        file.seek(12)
        while len(header := file.read(8)) == 8:
            tag, size = struct.unpack("<4sI", header)
            next_chunk = file.tell() + size + size % 2
            if tag == b"fmt " and size >= 40:
                fmt = file.read(40)
                if fmt[:2] == b"\xfe\xff":
                    mask, = struct.unpack_from("<I", fmt, 20)
                    if mask and (labels != layout(labels) or labels == ACN
                                 or mask != sum(SPEAKERS[s][0] for s in labels)):
                        raise ValueError("channel_map conflicts with the source WAVE channel mask")
            elif tag == b"LIST" and 12 <= size <= 256:
                info = file.read(size)
                if info[:8] == b"INFOINAM" and info[12:].rstrip(b"\0") == b"ACN SN3D W Y Z X" and labels != ACN:
                    raise ValueError("channel_map conflicts with the source ambisonic order")
            elif tag == b"data":
                break
            file.seek(next_chunk)


def _wave(path, pcm, rate, bits, order, origin):
    """WAVEFORMATEXTENSIBLE PCM. Mask zero explicitly avoids assigning FOA speakers."""
    import numpy as np

    mask = 0 if order == ACN else sum(SPEAKERS[s][0] for s in order)
    stride = len(order) * (bits // 8)
    fmt = struct.pack("<HHIIHHHHI", 65534, len(order), rate, rate * stride, stride, bits,
                      22, bits, mask) + PCM_GUID
    title = ("ACN SN3D " if order == ACN else "Discrete ") + " ".join(order)
    header = _chunk(b"fmt ", fmt) + _chunk(b"LIST", b"INFO" + _chunk(b"INAM", title.encode() + b"\0"))
    if origin is not None:
        header += _chunk(b"bext", bytes(338) + struct.pack("<Q", origin) + bytes(256))
    raw = np.ascontiguousarray(pcm, dtype="<i2" if bits == 16 else "<i4")
    if bits == 24:
        raw = raw.view(np.uint8).reshape(-1, 4)[:, :3]
    size = 4 + len(header) + 8 + raw.nbytes + raw.nbytes % 2
    if size >= 2**32:
        raise ValueError("Spatial WAV exceeds the RIFF size limit")
    with path.open("xb") as file:
        file.write(struct.pack("<4sI4s", b"RIFF", size, b"WAVE") + header)
        file.write(struct.pack("<4sI", b"data", raw.nbytes))
        file.write(raw.tobytes())
        if raw.nbytes % 2:
            file.write(b"\0")
    with path.open("rb") as file:
        check = file.read(12 + len(header))
    if struct.unpack_from("<I", check, 40)[0] != mask or title.encode() + b"\0" not in check:
        raise ValueError("Spatial channel label readback mismatch")
    return mask, title


def _preview(path, samples, rate, order):
    import numpy as np

    # Two virtual cardioids facing ±45 degrees. Z vanishes in this horizontal preview.
    if order == ACN:
        matrix = [[.5, .5], [_SQ/2, -_SQ/2], [0, 0], [_SQ/2, _SQ/2]]
    else:
        matrix = [list(SPEAKERS[name][1:]) for name in order]
    stereo = samples @ np.asarray(matrix)
    gain = min(1., 32766 / max(1., float(np.abs(stereo).max()) * 32768))
    expected = stereo * gain * 32768
    with wave.open(str(path), "wb") as file:
        file.setparams((2, 2, rate, len(samples), "NONE", ""))
        file.writeframes(np.rint(expected).astype("<i2").tobytes())
    pcm, hz = wavcheck.read_wav16(path)
    if hz != rate or pcm.shape != expected.shape or np.max(abs(pcm - expected)) > .5:
        raise ValueError("Stereo preview readback mismatch")
    return dict(matrix=matrix, gain=gain, **wavcheck.analyze_pcm(pcm, hz))


def deliver(path, pcm, rate, bits, labels, origin=None):
    """Reorder once and compare every decoded channel with its declared input."""
    import numpy as np

    order = layout(labels)
    if pcm.shape[1] != len(labels):
        raise ValueError("channel_map length must match source channel count")
    indices = [labels.index(name) for name in order]
    mask, title = _wave(path, pcm[:, indices], rate, bits, order, origin)
    decoded, hz, depth = wavcheck.read_pcm(path, multichannel=True)
    if (rate != hz or depth != bits or decoded.shape != pcm.shape
            or any(not np.array_equal(decoded[:, i], pcm[:, j]) for i, j in enumerate(indices))):
        raise ValueError("Multichannel PCM readback mismatch")
    samples = decoded / (1 << (bits - 1))
    preview = _preview(path.with_name("downmix.wav"), samples, rate, order)
    qa = wavcheck.analyze_pcm(decoded, hz, bits=depth, multichannel=True)
    qa.update(wavcheck.pcm_health(decoded, depth))
    return dict(label=title, channel_mask=mask, input_order=labels, order=order,
                normalization="SN3D" if order == ACN else "discrete",
                axes="X front, Y left, Z up" if order == ACN else "WAVE speaker positions",
                pcm_verified=True, channel_peaks=dict(zip(order, np.abs(samples).max(axis=0).tolist())),
                downmix=preview, qa=qa)


def render(step, dest, resolve):
    """Pack mono stems without resampling or adding a synthetic room."""
    import json
    import numpy as np

    columns = []
    for name in step["stems"]:
        pcm, hz, depth = wavcheck.read_pcm(resolve(name))
        if pcm.shape[1] != 1 or (columns and (len(pcm), hz, depth) != (len(columns[0]), rate, bits)):
            raise ValueError("Spatial stems must be mono with the same rate, bit depth and frame count")
        rate, bits = hz, depth
        columns.append(pcm[:, 0])
    samples = np.column_stack(columns)
    encoded = {}
    labels = step.get("channel_map")
    if "directions" in step:
        yaw = step.get("listener_yaw", 0)
        weights = directions(step["directions"], yaw)
        labels = ACN
        samples = samples @ np.asarray(weights)
        encoded = dict(directions=step["directions"], listener_yaw=yaw, coefficients=weights,
                       world_axes="azimuth clockwise from forward, elevation positive up",
                       orientation_verified=True)
    scale = 1 << (bits-1)
    peak = float(np.abs(samples.astype(float)).max())
    if not peak:
        raise ValueError("Silent spatial render")
    gain = min(1., (scale-1) * 10**(step.get("peak_dbfs", -3)/20) / peak)
    master = np.rint(samples * gain).astype("<i2" if bits == 16 else "<i4")
    path = dest / "spatial.wav"
    report = deliver(path, master, rate, bits, labels)
    tail = master[-max(1, round(.05 * rate)):] / scale
    preview = report["downmix"]
    tail_rms = float(np.sqrt(np.mean(tail**2)))
    report.update(schema="artpipe.spatialsound.v2", gain=gain, **encoded,
                  stereo_output=preview["channels"] == 2 and not preview["clipped_samples"],
                  output=dict(report["qa"], tail_dbfs=wavcheck._dbfs(tail_rms) if tail_rms else -120.,
                              mono_downmix=preview["mono_downmix"]))
    (dest / "spatial.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return path

""" Conversion of ccv files to standard video files that keep the metadata of the ccv file.

Global metadata (the ccv header with the sensor offset, and the parameters of the conversion) is written as one JSON
string into the tag CCV_METADATA. Per-frame metadata (frame number, computer time, camera time) is written as a CSV
table with one row per frame of the video.

Matroska (.mkv) is the preferred container: the tag is a regular Matroska tag and the table is the attachment
ccv_frames.csv, both are written by ffmpeg while it encodes. In MP4, both are freeform atoms that are added with
mutagen after encoding (the table gzip-compressed and base64-encoded); other tools may drop them when they rewrite
the file.
"""

import base64
import csv
import gzip
import io
import json
import os
import struct
import subprocess
import tempfile
import warnings

import imageio
import imageio_ffmpeg
import numpy as np

from ccvtools import rawio  # noqa: registers the ccv format with imageio
from ccvtools.rawio.CamCommandoFormat import FRAME_FIELDS

METADATA_TAG = "CCV_METADATA"
FRAMES_TAG = "CCV_FRAMES"  # MP4 only
FRAMES_ATTACHMENT = "ccv_frames.csv"  # Matroska only
METADATA_FORMAT_VERSION = 1

MP4_EXTENSIONS = (".mp4", ".m4v", ".mov")
_MP4_ATOM = "----:ccvtools:"

# Columns of the per-frame table. source_frame is the position of the frame in the ccv file, index the frame number
# that the camera software stored with the frame. extra holds the bytes that follow the known fields of a frame, as
# hex digits (at most MAX_EXTRA_BYTES of them).
MAX_EXTRA_BYTES = 16
FRAME_DTYPE = np.dtype([("source_frame", np.int64),
                        ("index", np.uint32),
                        ("timestamp_computer", np.float64),
                        ("timestamp_cam", np.uint64),
                        ("extra", f"U{2 * MAX_EXTRA_BYTES}")])


# ---------------------------------------------------------------------------------------------------------------------
# Reading from the ccv file
# ---------------------------------------------------------------------------------------------------------------------

def header_to_dict(header):
    """ ccv header as a dict of plain Python types """
    result = {key: value for key, value in dict(header).items() if key not in ("_io", "frame_count_offset")}
    result["camera_type"] = header.camera_type.data.decode("ascii")
    result["image_type"] = header.image_type.data.decode("ascii")
    if header.sensor is not None:
        result["sensor"] = {"offset": [int(v) for v in header.sensor.offset],
                            "size": [int(v) for v in header.sensor.size],
                            "clock": int(header.sensor.clock),
                            "exposure": float(header.sensor.exposure),
                            "gain": float(header.sensor.gain)}
    return result


def read_ccv_frame_metadata(ccv_file, idx_range=None, progress=False):
    """ Per-frame metadata of a ccv file as a structured array (FRAME_DTYPE), read without the images """
    with imageio.get_reader(ccv_file) as reader:
        header = reader.header
        if header.packed:
            pixel_bytes = int(np.ceil(header.height * header.width * header.bits_per_pixel / 8))
        else:
            pixel_bytes = int(header.height) * int(header.width)
        header_size, frame_bytes, frame_count = int(header.header_size), int(header.frame_bytes_on_disk), int(
            header.frame_count)
    if idx_range is None:
        idx_range = range(frame_count)
    fields_bytes = min(frame_bytes - pixel_bytes, FRAME_FIELDS.size + MAX_EXTRA_BYTES)

    frames = np.zeros(len(idx_range), dtype=FRAME_DTYPE)
    iterator = enumerate(idx_range)
    if progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, total=len(idx_range), desc="Reading frame metadata")
    with open(ccv_file, "rb", buffering=0) as file:
        for i, fr_idx in iterator:
            fr_idx = int(fr_idx)
            if not 0 <= fr_idx < frame_count:
                raise IndexError(f"Frame index {fr_idx} out of range (0 - {frame_count - 1})")
            file.seek(header_size + frame_bytes * fr_idx + pixel_bytes)
            data = file.read(fields_bytes)
            if len(data) < FRAME_FIELDS.size:
                raise IOError(f"Could not read the metadata of frame {fr_idx}: {ccv_file} ends early")
            index, computer_time, cam_time = FRAME_FIELDS.unpack_from(data)
            frames[i] = (fr_idx, index, computer_time, cam_time, data[FRAME_FIELDS.size:].hex())
    return frames


# ---------------------------------------------------------------------------------------------------------------------
# Per-frame table as CSV
# ---------------------------------------------------------------------------------------------------------------------

def frames_to_csv(frames):
    """ Per-frame table as CSV text. Numbers are written so that they are read back exactly. """
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FRAME_DTYPE.names)
    for row in frames.tolist():  # tolist gives Python ints and floats, repr of a float round-trips
        writer.writerow([repr(v) if isinstance(v, float) else v for v in row])
    return out.getvalue()


def frames_from_csv(text):
    """ Reads the CSV text of a per-frame table into a structured array (FRAME_DTYPE) """
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) == 0:
        raise ValueError("Per-frame table is empty")
    names = rows[0]
    frames = np.zeros(len(rows) - 1, dtype=FRAME_DTYPE)
    for name in FRAME_DTYPE.names:
        if name not in names:
            continue
        col = names.index(name)
        kind = FRAME_DTYPE[name].kind
        if kind == "f":
            frames[name] = [float(row[col]) for row in rows[1:]]
        elif kind in "iu":
            frames[name] = [int(row[col]) for row in rows[1:]]
        else:
            frames[name] = [row[col] for row in rows[1:]]
    return frames


# ---------------------------------------------------------------------------------------------------------------------
# Reading from a converted video
# ---------------------------------------------------------------------------------------------------------------------

def _is_mp4(video_file):
    return str(video_file).lower().endswith(MP4_EXTENSIONS)


def metadata_from_tags(tags):
    """ Global ccv metadata from the tags of a video file (e.g. PyAV's container.metadata or imageio's immeta).
    Returns None if the video does not hold ccv metadata. """
    if tags is None:
        return None
    for key, value in tags.items():
        if isinstance(key, str) and key.upper() == METADATA_TAG:
            if isinstance(value, bytes):
                value = value.decode("utf-8")
            try:
                return json.loads(value)
            except (TypeError, ValueError):
                warnings.warn(f"Tag {METADATA_TAG} does not hold valid JSON")
                return None
    return None


def _parse_ffmetadata(text):
    """ Global tags of ffmpeg's ffmetadata output """
    tags = {}
    key, value, target, escaped = [], [], None, False
    for line in text.split("\n"):
        if target is None:
            if line.startswith("["):  # Sections of streams and chapters follow the global tags
                break
            if line.startswith((";", "#")) or line == "":
                continue
            key, value = [], []
            target = key
        for char in line:
            if escaped:
                target.append(char)
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == "=" and target is key:
                target = value
            else:
                target.append(char)
        if escaped:  # Escaped line break: the value goes on in the next line
            target.append("\n")
            escaped = False
        else:
            tags["".join(key)] = "".join(value)
            target = None
    return tags


def read_metadata(video_file):
    """ Global ccv metadata of a converted video, or of a ccv file, as a dict with the entries 'header' (the ccv
    header, with header['sensor']['offset']) and, for a converted video, 'conversion'. None if a video holds none. """
    video_file = str(video_file)
    if video_file.lower().endswith(".ccv"):
        with imageio.get_reader(video_file) as reader:
            return {"format_version": METADATA_FORMAT_VERSION, "header": header_to_dict(reader.header)}
    if _is_mp4(video_file):
        from mutagen.mp4 import MP4
        value = MP4(video_file).get(_MP4_ATOM + METADATA_TAG)
        return None if not value else metadata_from_tags({METADATA_TAG: bytes(value[0])})
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", video_file,
                             "-f", "ffmetadata", "pipe:1"], capture_output=True)
    if result.returncode != 0:
        raise IOError(f"Could not read the tags of {video_file}: {result.stderr.decode(errors='replace')}")
    return metadata_from_tags(_parse_ffmetadata(result.stdout.decode("utf-8")))


def read_frame_metadata(video_file):
    """ Per-frame metadata of a converted video, or of a ccv file, as a structured array (FRAME_DTYPE) with one row
    per frame. None if a video holds none. """
    video_file = str(video_file)
    if video_file.lower().endswith(".ccv"):
        return read_ccv_frame_metadata(video_file)
    if _is_mp4(video_file):
        from mutagen.mp4 import MP4
        value = MP4(video_file).get(_MP4_ATOM + FRAMES_TAG)
        return None if not value else frames_from_csv(gzip.decompress(base64.b64decode(bytes(value[0]))))
    # ffmpeg writes the attachment and then ends with an error, because no output file is given
    result = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error",
                             f"-dump_attachment:m:filename:{FRAMES_ATTACHMENT}", "pipe:1", "-i", video_file],
                            capture_output=True)
    if len(result.stdout) == 0:
        return None
    return frames_from_csv(result.stdout)


# ---------------------------------------------------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------------------------------------------------

def _write_mp4_metadata(video_file, metadata_json, frames_csv):
    from mutagen.mp4 import MP4, MP4FreeForm, AtomDataType
    media_file = MP4(video_file)
    media_file[_MP4_ATOM + METADATA_TAG] = [MP4FreeForm(metadata_json.encode("utf-8"), dataformat=AtomDataType.UTF8)]
    # Text, not binary: readers that hand out tags as strings would fail on binary data
    frames = base64.b64encode(gzip.compress(frames_csv.encode("utf-8"), mtime=0))
    media_file[_MP4_ATOM + FRAMES_TAG] = [MP4FreeForm(frames, dataformat=AtomDataType.UTF8)]
    media_file.save()


def convert(ccv_file, video_file, idx_range=None, fps=25, codec="libx264", quality=10, min_contrast=0,
            max_contrast=None, out_type=np.uint8, resize=None, macro_block_size=None, progress=True):
    """ Converts a ccv file into a video file that holds the metadata of the ccv file (see module documentation).

    The ccv file is preserved completely if the frames are stored without loss and without change: codec ffv1 in a
    Matroska file, 8 bit images, and default values for contrast and resize.
    """
    from ccvtools import __version__
    ccv_file, video_file = str(ccv_file), str(video_file)

    reader = imageio.get_reader(ccv_file)
    header = reader.header
    if header.image_type.data != b'Mono8':
        warnings.warn(f"Pixelformat not defined for {header.image_type.data}")
    if idx_range is None:
        idx_range = range(header.frame_count)

    if macro_block_size is None:
        # ffv1 stores gray images of any size. Other codecs may store colours at half resolution, which needs even
        # sizes. imageio rescales(!) images whose size is not a multiple of macro_block_size.
        macro_block_size = 1 if codec == "ffv1" else 2

    in_size = [int(header.width), int(header.height)]
    if resize is None:
        size = list(in_size)
    elif isinstance(resize, str):
        size = [int(s) for s in resize.split(",")]
    elif isinstance(resize, int):
        size = [in_size[0] // resize, in_size[1] // resize]
    else:
        size = [int(s) for s in resize]
    out_size = [-(-s // macro_block_size) * macro_block_size for s in size]
    if out_size != size:
        warnings.warn(f"Frames are rescaled from {size} to {out_size} to fit macro_block_size={macro_block_size}")

    frames = read_ccv_frame_metadata(ccv_file, idx_range, progress=progress)
    frames_csv = frames_to_csv(frames)

    metadata = {
        "format_version": METADATA_FORMAT_VERSION,
        "ccvtools_version": __version__,
        "source_file": os.path.basename(ccv_file),
        "header": header_to_dict(header),
        "conversion": {
            "frame_count": len(idx_range),
            "size": out_size,
            "scale": [out_size[0] / in_size[0], out_size[1] / in_size[1]],
            "fps": fps,
            "codec": codec,
            "quality": quality,
            "min_contrast": min_contrast,
            "max_contrast": max_contrast,
            "out_type": np.dtype(out_type).name,
        },
    }

    # No entries with value None: the metadata ends up in files that cannot hold it (e.g. .mat files of calibcam)
    if isinstance(idx_range, range):
        metadata["conversion"]["frame_range"] = [idx_range.start, idx_range.stop, idx_range.step]

    is_mp4 = _is_mp4(video_file)
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_params = []
        if not is_mp4:
            if max_contrast is None:  # Known only with the first frame, as in the frame loop below
                metadata["conversion"]["max_contrast"] = int(
                    np.iinfo(np.uint16 if header.packed else np.uint8).max)
            attachment = os.path.join(tmp_dir, FRAMES_ATTACHMENT)
            with open(attachment, "w", encoding="utf-8", newline="") as file:
                file.write(frames_csv)
            output_params = ["-metadata", f"{METADATA_TAG}={json.dumps(metadata)}",
                             "-attach", attachment,
                             "-metadata:s:t", "mimetype=text/csv",
                             "-metadata:s:t", f"filename={FRAMES_ATTACHMENT}"]

        writer = imageio.get_writer(video_file, fps=fps, codec=codec, quality=quality, pixelformat="gray",
                                    macro_block_size=macro_block_size, output_params=output_params)
        try:
            iterator = enumerate(idx_range)
            if progress:
                from tqdm import tqdm
                iterator = tqdm(iterator, total=len(idx_range), desc="Converting")
            prev_fr_idx = None
            for i, fr_idx in iterator:
                # Set point in case iterator is not consecutive
                if prev_fr_idx is None or not fr_idx - prev_fr_idx == 1:
                    im = reader.get_data(fr_idx)
                else:
                    im = reader.get_next_data()
                im = np.asarray(im)  # Plain array instead of imageio's array class

                if size != in_size:
                    from PIL import Image
                    im = np.array(Image.fromarray(im).resize(size))

                # Get max value of movie if not specified
                if i == 0 and max_contrast is None:
                    max_contrast = np.iinfo(im.dtype).max
                    metadata["conversion"]["max_contrast"] = int(max_contrast)

                # Adjust contrast
                np.clip(im, min_contrast, max_contrast, out=im)
                im -= min_contrast
                if np.iinfo(out_type).max != max_contrast - min_contrast:
                    im = np.uint64(im)
                    im = im * np.iinfo(out_type).max / (max_contrast - min_contrast)
                writer.append_data(out_type(im))
                prev_fr_idx = fr_idx
        finally:
            writer.close()
            reader.close()

    if is_mp4:
        _write_mp4_metadata(video_file, json.dumps(metadata), frames_csv)

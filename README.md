# ccvtools
Includes imageio filter and some commandline tools to work with the CCV data format, used by the BBO lab at MPI-NB.

## Installation
Install with `pip install bbo-ccvtools`.

## Usage
### Imageio
```
from ccvtools import rawio
import imageio.v2 as iio
reader = iio.get_reader("video.ccv")
```
to add ccv support to imageio.

### Command line
#### Create a compressed movie with
```python -m ccvtools -a convert --quality [quality between 1 and 10, suggestion 7] --fps [your frame rate] [ccv_file]```

The result will be in the same location with additional extension .mkv.
Alternatively, specify an output file with `-o [output file]` (`.mkv` or `.mp4`).

Specify a frame idx range with `--idxrange [startidx] [endidx]`.
Note that these are python slice indices, so first frame is 0, and `--idxrange 10 20` would be equivalent to MATLABs 11:20 (sic!).

The default codec is `libx264`, which is lossy. Use `--codec ffv1` for a lossless video.

`--fps` is the frame rate of the video file (default 25). It is not taken from the ccv file, as ccv files of
externally triggered recordings do not hold a meaningful frame rate.

### Conversion to standard video files
```
from ccvtools import conversion
conversion.convert("video.ccv", "video.mkv", codec="ffv1")
```
converts a ccv file, or the frames given as `idx_range`, into a video file. `ccvtools.ccv.convert` is the same
function under its previous name.

The video keeps the metadata of the ccv file:

- **Global metadata**: the complete ccv header, including the offset of the recorded field on the sensor
  (`header.sensor.offset`), and the parameters of the conversion. It is stored as JSON in the tag `CCV_METADATA`.
- **Per-frame metadata**: a CSV table with one row per frame of the video and the columns
  - `source_frame`: position of the frame in the ccv file (starts at 0),
  - `index`: frame number that was stored with the frame,
  - `timestamp_computer`: time of the computer,
  - `timestamp_cam`: time of the camera,
  - `extra`: bytes that follow these fields in the ccv file, as hex digits.

**Matroska (`.mkv`) is the preferred container.** There, the global metadata is a regular tag and the table is the
attachment `ccv_frames.csv`. Both can be read with standard tools, e.g.
```
ffprobe -show_entries format_tags=CCV_METADATA video.mkv
ffmpeg -dump_attachment:t:0 ccv_frames.csv -i video.mkv
```
(the second command writes the file and then complains that no output file was specified).

MP4 is supported, but not recommended: both are stored as freeform atoms, the table gzip-compressed and
base64-encoded, and other tools may drop them when they rewrite the file.

Read the metadata of a converted video (or of a ccv file) with
```
metadata = conversion.read_metadata("video.mkv")      # dict, None if the video holds no ccv metadata
offset = metadata["header"]["sensor"]["offset"]
frames = conversion.read_frame_metadata("video.mkv")  # numpy structured array, one row per frame
frames["timestamp_cam"]
```
[svidreader](https://github.com/bbo-lab/videoreader) returns the sensor data of converted videos in
`get_meta_data()["sensor"]`, as for ccv files.

A video holds the complete information of the ccv file if the images are stored without loss and unchanged:
codec `ffv1` in a Matroska file, a ccv file with 8 bit per pixel, all frames, and the default values for contrast
and resize. Images with 10 bit per pixel are scaled from the range `min_contrast` ... `max_contrast` to 8 bit;
give `max_contrast=1023` (`--maxcontrast 1023`) to use their full range.

#### Verification
`verify` (`--verify` on the command line) checks after the conversion that the video reproduces the ccv file
bit-identically. For this, the ccv file is rebuilt from the video alone and compared with the original: the header,
and for each frame the image and the per-frame fields. It is off by default.

- `verify="quick"`: header and the first 500 frames,
- `verify="full"`: header and all frames of the video,
- `verify="regenerate"`: as `"full"`, and the rebuilt ccv file is written next to the video as
  `[video name].regenerated.ccv` for an independent comparison with the original, e.g. by checksum. It needs as much
  space as the ccv file and a conversion of all frames.

```
conversion.convert("video.ccv", "video.mkv", codec="ffv1", verify="full")
python -m ccvtools -a convert --codec ffv1 --verify full video.ccv
```
A difference raises `conversion.VerificationError`. The check is refused before the conversion if the images are
changed (more than 8 bit per pixel, contrast, resize). `"full"` and `"regenerate"` print the MD5 checksum of the
rebuilt ccv file if the video holds all frames. An existing video is checked with
`conversion.verify_conversion("video.ccv", "video.mkv", mode="full")`; `conversion.rebuild_ccv("video.mkv")` yields
the bytes of the ccv file from the video.

Images keep their size: for codecs other than `ffv1`, width and height should be even, otherwise the images are
rescaled to the next even size (with a warning, and recorded in the metadata as `conversion.scale`).

## Tests
```
pip install pytest
python -m pytest
```

## License

Copyright (c) 2021, BBO lab @ Max Planck Institute for Neurobiology of Behavior — caesar.

ccvtools is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option)
any later version (LGPL-3.0-or-later). It is distributed without any warranty. See `LICENSE` (GNU Lesser General
Public License) and `COPYING` (GNU General Public License, which the former refers to).

The files in `ccvtools/rawio` carry their own copyright notice.

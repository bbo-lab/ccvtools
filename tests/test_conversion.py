""" Tests of ccvtools.conversion with small synthetic ccv files (run with pytest) """

import sys

import imageio
import numpy as np
import pytest

from ccvtools import ccv, conversion
from ccvtools.rawio.CamCommandoFormat import FRAME_FIELDS
from ccvtools.rawio.ccv_header import CamCommandoHeader

WIDTH, HEIGHT, N_FRAMES = 64, 40, 12  # The height is not a multiple of 16
OFFSET = [8, 4]
EXTRA = b"\x2a"  # Byte that follows the known fields of each frame


def write_ccv(path, n_frames=N_FRAMES):
    """ Writes a ccv file (8 bit, header version 0.13) and returns its images and per-frame fields """
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, size=(n_frames, HEIGHT, WIDTH), dtype=np.uint8)
    # Frame numbers of the camera differ from the position in the file and have a gap
    indices = [1000 + i + (i >= 5) for i in range(n_frames)]
    times_computer = [3719714.3136999 + i / 227.7385561375541 for i in range(n_frames)]
    times_cam = [2 ** 63 + 5000123 * i for i in range(n_frames)]  # Not exact as a float

    fields = dict(header_size=0,
                  camera_type=dict(length=6, data=b"Basler"),
                  header_version=0.13,
                  image_type=dict(length=5, data=b"Mono8"),
                  bytes_per_pixel=1, bits_per_pixel=8,
                  frame_bytes_on_disk=WIDTH * HEIGHT + FRAME_FIELDS.size + len(EXTRA),
                  width=WIDTH, height=HEIGHT, frame_rate=227.7385561375541, packed=0, frame_count=n_frames,
                  sensor=dict(offset=OFFSET, size=[1456, 1088], clock=0, exposure=2.0, gain=15.0))
    fields["header_size"] = len(CamCommandoHeader.build(fields))
    with open(path, "wb") as file:
        file.write(CamCommandoHeader.build(fields))
        for i in range(n_frames):
            file.write(images[i].tobytes())
            file.write(FRAME_FIELDS.pack(indices[i], times_computer[i], times_cam[i]))
            file.write(EXTRA)
    return dict(images=images, index=indices, timestamp_computer=times_computer, timestamp_cam=times_cam)


@pytest.fixture
def ccv_file(tmp_path):
    path = tmp_path / "source.ccv"
    return str(path), write_ccv(path)


def read_video(video_file):
    """ Frames of a video as gray images, and the size of the video """
    with imageio.get_reader(video_file) as reader:
        size = reader.get_meta_data()["size"]
        frames = [np.asarray(frame)[:, :, 0] for frame in reader]
    return frames, size


def check_frames(frames, expected, source_frames):
    assert frames.dtype == conversion.FRAME_DTYPE
    assert frames["source_frame"].tolist() == list(source_frames)
    for name in ("index", "timestamp_computer", "timestamp_cam"):
        assert frames[name].tolist() == [expected[name][i] for i in source_frames], name
    assert set(frames["extra"].tolist()) == {EXTRA.hex()}


def test_synthetic_ccv_is_read(ccv_file):
    path, expected = ccv_file
    with imageio.get_reader(path) as reader:
        assert len(reader) == N_FRAMES
        assert np.array_equal(reader.get_data(3), expected["images"][3])
        assert reader.get_meta_data(3)["index"] == expected["index"][3]


def test_metadata_of_ccv(ccv_file):
    path, expected = ccv_file
    metadata = conversion.read_metadata(path)
    assert metadata["header"]["sensor"]["offset"] == OFFSET
    assert metadata["header"]["camera_type"] == "Basler"
    assert "conversion" not in metadata
    check_frames(conversion.read_frame_metadata(path), expected, range(N_FRAMES))


def test_ffv1_mkv_preserves_everything(ccv_file, tmp_path):
    path, expected = ccv_file
    video_file = str(tmp_path / "video.mkv")
    conversion.convert(path, video_file, codec="ffv1", progress=False)

    metadata = conversion.read_metadata(video_file)
    assert metadata["format_version"] == conversion.METADATA_FORMAT_VERSION
    assert metadata["source_file"] == "source.ccv"
    assert metadata["header"] == conversion.read_metadata(path)["header"]
    assert metadata["header"]["sensor"]["offset"] == OFFSET
    assert metadata["conversion"]["frame_range"] == [0, N_FRAMES, 1]
    assert metadata["conversion"]["size"] == [WIDTH, HEIGHT]
    assert metadata["conversion"]["scale"] == [1.0, 1.0]
    assert metadata["conversion"]["max_contrast"] == 255

    check_frames(conversion.read_frame_metadata(video_file), expected, range(N_FRAMES))

    frames, size = read_video(video_file)
    assert tuple(size) == (WIDTH, HEIGHT)
    assert len(frames) == N_FRAMES
    for frame, image in zip(frames, expected["images"]):
        assert np.array_equal(frame, image)


@pytest.mark.parametrize("idx_range", [range(2, 9), range(1, 12, 3), [5, 6, 7, 2, 10]])
def test_frame_selection(ccv_file, tmp_path, idx_range):
    path, expected = ccv_file
    video_file = str(tmp_path / "video.mkv")
    conversion.convert(path, video_file, idx_range, codec="ffv1", progress=False)

    metadata = conversion.read_metadata(video_file)
    assert metadata["conversion"]["frame_count"] == len(idx_range)
    if isinstance(idx_range, range):
        assert metadata["conversion"]["frame_range"] == [idx_range.start, idx_range.stop, idx_range.step]
    else:
        assert "frame_range" not in metadata["conversion"]
    check_frames(conversion.read_frame_metadata(video_file), expected, idx_range)

    frames, _ = read_video(video_file)
    assert len(frames) == len(idx_range)
    for frame, fr_idx in zip(frames, idx_range):
        assert np.array_equal(frame, expected["images"][fr_idx])


@pytest.mark.parametrize("extension", [".mkv", ".mp4"])
def test_lossy_codec_keeps_metadata_and_size(ccv_file, tmp_path, extension):
    """ Through the legacy entry point ccv.convert, with its default codec """
    path, expected = ccv_file
    video_file = str(tmp_path / ("video" + extension))
    ccv.convert(path, video_file, range(N_FRAMES))

    metadata = conversion.read_metadata(video_file)
    assert metadata["header"] == conversion.read_metadata(path)["header"]
    assert metadata["conversion"]["codec"] == "libx264"
    assert metadata["conversion"]["max_contrast"] == 255
    check_frames(conversion.read_frame_metadata(video_file), expected, range(N_FRAMES))

    frames, size = read_video(video_file)
    assert tuple(size) == (WIDTH, HEIGHT)  # Not rescaled to a multiple of 16
    assert len(frames) == N_FRAMES


def test_resize_is_recorded(ccv_file, tmp_path):
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    conversion.convert(path, video_file, codec="ffv1", resize=2, progress=False)
    metadata = conversion.read_metadata(video_file)
    assert metadata["conversion"]["size"] == [WIDTH // 2, HEIGHT // 2]
    assert metadata["conversion"]["scale"] == [0.5, 0.5]
    assert metadata["header"]["width"] == WIDTH
    _, size = read_video(video_file)
    assert tuple(size) == (WIDTH // 2, HEIGHT // 2)


def test_rescaling_to_macro_blocks_warns(ccv_file, tmp_path):
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    with pytest.warns(UserWarning, match="rescaled"):
        conversion.convert(path, video_file, codec="ffv1", macro_block_size=16, progress=False)
    metadata = conversion.read_metadata(video_file)
    assert metadata["conversion"]["size"] == [WIDTH, 48]
    assert metadata["conversion"]["scale"] == [1.0, 48 / HEIGHT]


def test_special_characters_in_file_name(tmp_path):
    """ The tag is read through ffmpeg's ffmetadata format, which escapes some characters """
    path = tmp_path / "we=ird;#na\\me.ccv"
    write_ccv(path, n_frames=3)
    video_file = str(tmp_path / "video.mkv")
    conversion.convert(str(path), video_file, codec="ffv1", progress=False)
    assert conversion.read_metadata(video_file)["source_file"] == path.name


@pytest.mark.parametrize("extension", [".mkv", ".mp4"])
def test_video_without_ccv_metadata(tmp_path, extension):
    video_file = str(tmp_path / ("plain" + extension))
    with imageio.get_writer(video_file, macro_block_size=2) as writer:
        for i in range(3):
            writer.append_data(np.full((32, 32, 3), 50 * i, dtype=np.uint8))
    assert conversion.read_metadata(video_file) is None
    assert conversion.read_frame_metadata(video_file) is None


def test_frames_csv_is_exact():
    frames = np.zeros(4, dtype=conversion.FRAME_DTYPE)
    frames["source_frame"] = [0, 1, 2, 2 ** 40]
    frames["index"] = [0, 1, 2 ** 31, 2 ** 32 - 1]
    frames["timestamp_computer"] = [0.1, 1 / 3, 3719714.3136999, 1e-300]
    frames["timestamp_cam"] = [0, 1, 2 ** 53 + 1, 2 ** 64 - 1]
    frames["extra"] = ["", "00", "2a", "00ff"]
    text = conversion.frames_to_csv(frames)
    assert text.splitlines()[0] == "source_frame,index,timestamp_computer,timestamp_cam,extra"
    assert np.array_equal(conversion.frames_from_csv(text), frames)
    assert np.array_equal(conversion.frames_from_csv(text.encode("utf-8")), frames)


def test_metadata_from_tags():
    assert conversion.metadata_from_tags(None) is None
    assert conversion.metadata_from_tags({"ENCODER": "Lavf"}) is None
    assert conversion.metadata_from_tags({"ccv_metadata": '{"header": {}}'}) == {"header": {}}
    assert conversion.metadata_from_tags({"CCV_METADATA": b'{"header": {}}'}) == {"header": {}}
    with pytest.warns(UserWarning):
        assert conversion.metadata_from_tags({"CCV_METADATA": "no json"}) is None


def read_bytes(path):
    with open(path, "rb") as file:
        return file.read()


@pytest.mark.parametrize("fps", [25, 227.7385561375541])
def test_verify_regenerate(ccv_file, tmp_path, fps):
    """ The ccv file that is written from the video alone is the original, byte by byte """
    import hashlib
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    result = conversion.convert(path, video_file, codec="ffv1", fps=fps, progress=False, verify="regenerate")
    assert result["identical"] and result["header_identical"]
    assert result["frames_checked"] == N_FRAMES
    assert result["regenerated_file"] == str(tmp_path / "video.regenerated.ccv")
    assert read_bytes(result["regenerated_file"]) == read_bytes(path)
    assert result["md5"] == hashlib.md5(read_bytes(path)).hexdigest()


def test_verify_full_and_quick(ccv_file, tmp_path, monkeypatch):
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    result = conversion.convert(path, video_file, codec="ffv1", progress=False, verify="full")
    assert result["identical"] and result["frames_checked"] == N_FRAMES and "md5" in result
    assert not (tmp_path / "video.regenerated.ccv").exists()

    monkeypatch.setattr(conversion, "QUICK_FRAMES", 5)
    result = conversion.verify_conversion(path, video_file, mode="quick", progress=False)
    assert result["identical"] and result["frames_checked"] == 5 and "md5" not in result
    assert conversion.convert(path, video_file, codec="ffv1", progress=False) is None  # No check by default


def test_verify_part_of_the_frames(ccv_file, tmp_path):
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    idx_range = [5, 6, 7, 2, 10]
    result = conversion.convert(path, video_file, idx_range, codec="ffv1", progress=False, verify="full")
    assert result["identical"] and result["frames_checked"] == len(idx_range) and "md5" not in result
    with pytest.raises(ValueError, match="all frames"):
        conversion.verify_conversion(path, video_file, mode="regenerate", progress=False)
    with pytest.raises(ValueError, match="all frames"):
        conversion.convert(path, video_file, idx_range, codec="ffv1", progress=False, verify="regenerate")


def test_verify_finds_differences(ccv_file, tmp_path):
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    conversion.convert(path, video_file, codec="ffv1", progress=False)
    frame_bytes = WIDTH * HEIGHT + FRAME_FIELDS.size + len(EXTRA)
    header_size = len(read_bytes(path)) - N_FRAMES * frame_bytes

    def changed_copy(name, position):
        data = bytearray(read_bytes(path))
        data[position] ^= 1
        changed = tmp_path / name
        changed.write_bytes(data)
        return str(changed)

    # One pixel of frame 7, one byte of the per-frame fields of frame 9, one byte of the header
    with pytest.raises(conversion.VerificationError, match="first in frame 7") as error:
        conversion.verify_conversion(changed_copy("pixel.ccv", header_size + 7 * frame_bytes + 100), video_file,
                                     progress=False)
    assert error.value.result["different_images"] == 1 and error.value.result["different_fields"] == 0
    with pytest.raises(conversion.VerificationError, match="first in frame 9") as error:
        conversion.verify_conversion(changed_copy("fields.ccv", header_size + 10 * frame_bytes - 3), video_file,
                                     progress=False)
    assert error.value.result["different_images"] == 0 and error.value.result["different_fields"] == 1
    with pytest.raises(conversion.VerificationError, match="header differs"):
        conversion.verify_conversion(changed_copy("header.ccv", header_size - 1), video_file, progress=False)


def test_verify_fails_for_lossy_codec(ccv_file, tmp_path):
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    with pytest.warns(UserWarning, match="lossless"), pytest.raises(conversion.VerificationError):
        conversion.convert(path, video_file, codec="libx264", progress=False, verify="full")


def test_verify_is_refused_for_changed_images(ccv_file, tmp_path):
    path, _ = ccv_file
    video_file = str(tmp_path / "video.mkv")
    with pytest.raises(ValueError, match="resized"):
        conversion.convert(path, video_file, codec="ffv1", resize=2, progress=False, verify="quick")
    with pytest.raises(ValueError, match="contrast"):
        conversion.convert(path, video_file, codec="ffv1", max_contrast=100, progress=False, verify="quick")
    with pytest.raises(ValueError, match="verify has to be"):
        conversion.convert(path, video_file, codec="ffv1", progress=False, verify="everything")
    assert not (tmp_path / "video.mkv").exists()  # Refused before the conversion


def test_command_line_verify(ccv_file, monkeypatch, capsys):
    from ccvtools.__main__ import main
    path, _ = ccv_file
    monkeypatch.setattr(sys, "argv", ["ccvtools", path, "-a", "convert", "--codec", "ffv1", "--verify",
                                      "regenerate"])
    main()
    assert "Verified (regenerate)" in capsys.readouterr().out
    assert read_bytes(path + ".regenerated.ccv") == read_bytes(path)


def test_command_line(ccv_file, tmp_path, monkeypatch):
    from ccvtools.__main__ import main
    path, expected = ccv_file
    monkeypatch.setattr(sys, "argv", ["ccvtools", path, "-a", "convert", "--codec", "ffv1", "--idxrange", "2", "6"])
    main()
    video_file = path + ".mkv"  # Matroska is the default container
    assert conversion.read_metadata(video_file)["header"]["sensor"]["offset"] == OFFSET
    check_frames(conversion.read_frame_metadata(video_file), expected, range(2, 6))

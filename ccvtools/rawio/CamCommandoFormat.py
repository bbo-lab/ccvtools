# (c) 2019 Florian Franzen <Florian.Franzen@gmail.com >
import os

from imageio.core import Format

from os import SEEK_SET
import numpy as np

from ccvtools.rawio.utils import unpack_bits_16_10
from ccvtools.rawio.ccv_header import CamCommandoHeader

import logging
import struct
import threading
logger = logging.getLogger(__name__)

# Fields that follow the image of each frame: index (Int32ul), computer time (Float64l), camera time (Int64ul)
FRAME_FIELDS = struct.Struct('<IdQ')

class CamCommandoFormat(Format):
    """ Adds support to read ccv files with the imagio library """

    def _can_read(self, request):
        # The request object has:
        # request.filename: a representation of the source (only for reporting)
        # request.firstbytes: the first 256 bytes of the file.
        # request.mode[0]: read or write mode
        # request.mode[1]: what kind of data the user expects: one of 'iIvV?'

        try:
            # Check for CCV header
            header = CamCommandoHeader.parse(request.firstbytes)
            # Newer file version not supported
            assert (header.header_version <= 0.13)
            # Packed files with 10 bits per pixel and unpacked files with 8 bits per pixel are supported.
            if header.packed:
                assert header.bits_per_pixel == 10
            else:
                assert header.bits_per_pixel == 8
            # ToDo: Check file size based on frame count and replace asserts
        except:
            return False

        return True

    class Reader(Format.Reader):
        # Frames that are requested in sequence are read ahead in blocks, each with a single large read. The blocks
        # start at one frame and double with every sequential block up to this size (bytes); a jump to another
        # position starts again at one frame, so that random access does not read more than it needs.
        # Reading every frame on its own (plus small buffered reads for the fields after it) is very slow on
        # parallel file systems. Give max_block_bytes=0 to imageio's get_reader to switch reading ahead off.
        max_block_bytes = 64 * 2 ** 20

        def _open(self, max_block_bytes=None):
            # Parse header
            self.header = CamCommandoHeader.parse_stream(self.request.get_file())

            self.size = (self.header.width, self.header.height)
            if max_block_bytes is not None:
                self.max_block_bytes = int(max_block_bytes)
            if self.header.packed:
                # Packed files with 10 bits per pixel
                self._pixel_bytes = int(np.ceil(self.header.height * self.header.width
                                                * self.header.bits_per_pixel / 8))
            else:
                # Unpacked files with 8 bits per pixel
                self._pixel_bytes = int(self.header.height) * int(self.header.width)
            self._lock = threading.Lock()
            self._block = None  # bytearray with frames _block_start ... _block_start + _block_count - 1
            self._block_start = 0
            self._block_count = 0
            self._block_frames = 1  # Number of frames that the next sequential block is made of

            self.meta = {
                "size": self.size,
                "fps": self.header.frame_rate,
                "length": self.header.frame_count,
                "camera_type": self.header.camera_type.data,
                "image_type": self.header.image_type.data}

            if self.header.header_version >= 0.12:
                self.meta["sensor"] = self.header.sensor

        def _get_length(self):
            # Return number of frames
            return self.header.frame_count

        def _get_data(self, index):
            # If index comes in as an int32, offset will become 32bit which may be too small for some realistic numbers
            index = int(index)

            # Check if requested index is in range
            if index < 0 or index >= self.header.frame_count:
                raise IndexError(f"Image index {index} out of range (0 - {self.header.frame_count - 1})")

            dimension = (self.header.height, self.header.width)
            with self._lock:
                if not self._block_start <= index < self._block_start + self._block_count:
                    self._load_block(index)
                offset = (index - self._block_start) * self.header.frame_bytes_on_disk
                rawdata = np.frombuffer(self._block, np.uint8, self._pixel_bytes, offset)
                if self.header.packed:
                    # Packed files with 10 bits per pixel
                    frame = unpack_bits_16_10(rawdata).reshape(dimension)  # type: np.uint16
                else:
                    # Unpacked files with 8 bits per pixel. Copy: the frame must not keep the whole block alive
                    frame = rawdata.reshape(dimension).copy()
                # Additional fields
                meta = self._frame_fields(self._block, offset + self._pixel_bytes)

            return frame, meta

        def _load_block(self, index):
            """ Reads the frame and, if frames are read in sequence, a growing number of frames after it """
            frame_bytes = self.header.frame_bytes_on_disk
            sequential = self._block_count > 0 and index == self._block_start + self._block_count
            max_frames = max(1, self.max_block_bytes // frame_bytes)
            self._block_frames = min(self._block_frames * 2, max_frames) if sequential else 1
            count = min(self._block_frames, self.header.frame_count - index)

            self._block, self._block_count = None, 0  # Free the old block before the new one is allocated
            block = bytearray(count * frame_bytes)
            view = memoryview(block)
            # Seek to requested frame in file
            self._seek(self.header.header_size + frame_bytes * index)
            file, read = self.request.get_file(), 0
            while read < len(block):
                n = file.readinto(view[read:])
                if not n:
                    break
                read += n
            # File may end early, the last frame is complete if image and additional fields are there
            complete = read // frame_bytes
            if read - complete * frame_bytes >= self._pixel_bytes + FRAME_FIELDS.size:
                complete += 1
            if complete == 0:
                raise IOError(f"Could not read frame {index}: file ends after {read} of {frame_bytes} bytes")
            self._block, self._block_start, self._block_count = block, index, complete

        @staticmethod
        def _frame_fields(buffer, offset=0):
            index, computer_time, cam_time = FRAME_FIELDS.unpack_from(buffer, offset)
            return {"index": index,
                    "timestamp": computer_time,
                    "timestamp_computer": computer_time,
                    "timestamp_cam": cam_time,
                    }

        def _get_meta_data(self, index):
            if index is None:
                return self.meta

            # If index comes in as an int32, offset will become 32bit which may be too small for some realistic numbers
            index = int(index)

            with self._lock:
                if self._block_start <= index < self._block_start + self._block_count:
                    return self._frame_fields(self._block, (index - self._block_start)
                                              * self.header.frame_bytes_on_disk + self._pixel_bytes)

                # Move to end of frame
                offset = self.header.header_size \
                         + self.header.frame_bytes_on_disk * index \
                         + self._pixel_bytes
                self._seek(offset)

                # Read in additional fields
                return self._frame_fields(self.request.get_file().read(FRAME_FIELDS.size))

        def _close(self):
            self._block, self._block_count = None, 0

        def _seek(self, offset: int):
            try:
                self.request.get_file().seek(offset, SEEK_SET)
            except OSError as e:
                logger.error("Requested offset: ", f"{offset} ({type(offset)})")
                logger.error("header_size: ", f"{self.header.header_size} ({type(self.header.header_size)})")
                logger.error("frame_bytes_on_disk: ", f"{self.header.frame_bytes_on_disk} ({type(self.header.frame_bytes_on_disk)})")
                logger.error("height: ", f"{self.header.height} ({type(self.header.height)})")
                logger.error("width: ", f"{self.header.width} ({type(self.header.width)})")

                logger.error("File handle: ", type(self.request.get_file()))
                try:
                    fd = self.request.get_file().fileno()  # Raises ValueError if closed
                    logger.error("File descriptor:", type(fd))
                except ValueError:
                    logger.error("Invalid or closed file object")
                    raise e
                logger.error("File: ", self.request.get_file().name)
                logger.error("File seekable: ", self.request.get_file().seekable())
                logger.error("File position: ", self.request.get_file().tell())
                logger.error("File readable: ", os.access(self.request.get_file().name, os.R_OK))
                raise e

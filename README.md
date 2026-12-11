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
Alternatively, specify an output file with `-o [output file]`.

Specify a frame idx range with `--idxrange [startidx] [endidx]`.
Note that these are python slice indices, so first frame is 0, and `--idxrange 10 20` would be equivalent to MATLABs 11:20 (sic!).

## License

Copyright (c) 2021, BBO lab @ Max Planck Institute for Neurobiology of Behavior — caesar.

ccvtools is free software: you can redistribute it and/or modify it under the terms of the GNU Lesser General
Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option)
any later version (LGPL-3.0-or-later). It is distributed without any warranty. See `LICENSE` (GNU Lesser General
Public License) and `COPYING` (GNU General Public License, which the former refers to).

The files in `ccvtools/rawio` carry their own copyright notice.

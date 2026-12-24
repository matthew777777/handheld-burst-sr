# Handheld burst super-resolution (MFSRv2)

Takes a burst of RAW photos from a handheld camera and merges them into one cleaner, more detailed image, at the original size (1x) or
twice the width and height (2x). The small hand shake between the frames is what makes the extra detail possible.

![Rocks: one frame and the 2x merge of 16](assets/rocks_2x.png)

*Handheld phone burst, a 200 x 200 pixel part of the sensor. Left: one frame, demosaiced and enlarged 2x (bicubic). Right:
`./run.sh --scale 2` on all 16 frames, texture step included. Colours and brightness matched; shown at twice the 2x size.*

This is an independent implementation of

- *Handheld Multi-Frame Super-Resolution*, Wronski et al., SIGGRAPH 2019 ([arXiv:1905.03277](https://arxiv.org/abs/1905.03277))
- *Implementing Handheld Burst Super-Resolution*, Lafenetre, Facciolo, Eboli, IPOL 2023 ([doi:10.5201/ipol.2023.460](https://doi.org/10.5201/ipol.2023.460))

with our own changes against ghosts, checker patterns, false colour and noise ([python/DEVIATIONS.md](python/DEVIATIONS.md)).

| | Fast version | Reference |
|---|---|---|
| Command | `./run.sh` | `python python/mfsrv2.py` |
| Written in | C++ and Vulkan compute | Python and NumPy |
| Use it for | real photos | reading and checking the method, small crops |

The fast version has newer steps that the Python one does not have yet: motion tracking through the burst, camera motion from the whole
picture, KernelNet, the 2x checker network, the check for thin lines that moved (hair) and the false-colour rule for thin lines. Their pictures therefore differ a little.

## Quick start

macOS with Homebrew (on Linux install the same tools and a Vulkan driver):

```bash
brew install cmake ninja glslang vulkan-headers vulkan-loader molten-vk python
```

Put the DNG files of **one** burst in a folder, then:

```bash
./run.sh --in /path/to/burst --out output             # 1x
./run.sh --in /path/to/burst --out output --scale 2   # 2x
```

The result is `merged_1x.dng` (linear RGB, for any RAW editor) and a JPEG preview. The first run builds the program and installs the
Python packages into `.venv`.

| Option | Meaning |
|---|---|
| `--scale 1\|2` | output size, default 1 |
| `--ref N` | reference frame, counted from 0 in name order, default 0 |
| `--limit N` | use only N frames, the reference included; default all |
| `--name NAME` | output file name |
| `--no-preview` | write the DNG only |

16 frames of 12.5 MP on an 8 GB Apple M1 take about 40 s and 0.7 GB at 1x, about 45 s and 1.4 GB at 2x.

Settings are environment variables; the useful ones:

| Variable | Meaning |
|---|---|
| `MFSRV2_NO_KERNELNET=1` | 1x without KernelNet |
| `MFSRV2_NIGHT=1` | night cleaner for colour patches in very dark places (off by default) |
| `MFSRV2_NO_DEFECTS=1` | do not repair stuck pixels |

## Python reference

```bash
python -m pip install -r python/requirements.txt
python python/mfsrv2.py /path/to/burst --crop 1000,800,512,512 -s 2 -o crop   # part of a burst
python python/mfsrv2.py /path/to/burst --analytic-wronski -o paper            # the published method only
python python/mfsrv2.py --synthetic siemens -s 2 -o star                      # no photos needed
```

## How it works

1. **Noise**: measured from the burst itself; noise values stored in the files are ignored.
2. **Alignment**: tiles of every frame are matched to the reference frame, coarse to fine, then refined to a fraction of a pixel.
3. **Rejection**: places where a frame disagrees with the reference (moving people, leaves) are left out.
4. **Merge**: every output pixel gathers the original Bayer samples around it, weighted by a kernel that follows edges and widens in
   flat areas. There is no separate demosaicing. At 1x a small network (KernelNet) adjusts the kernels.
5. **Checker removal**: a small network finds places with a checker or zipper pattern and uses a safer merge there.
6. **Finish**: colour noise removal, texture, blown highlights, lens shading, DNG.

## Files

| Path | What |
|---|---|
| `python/mfsrv2/` | the method in Python, one file per step |
| `src/main/cpp/`, `shaders/nodes/` | the fast version |
| `python/native/burst.py`, `finish.py` | DNG in, DNG out, used by `run.sh` |
| `python/gen/` | synthetic bursts with known truth |
| `python/tests/` | `python python/tests/run.py`; two tests need the Kodak and McMaster pictures in `$MFSRV2_DATA/kodak` and `/mcmaster` |
| `host/build_android.sh` | the same program for Android arm64 (set `ANDROID_NDK`) |
| `python/DEVIATIONS.md` | every difference from the papers, with measurements; it is a working log and names some files that are not in this repo |

## Known limits

- One burst per folder, all frames the same size, Bayer sensors only.
- Fine repeating patterns and moving grass or water can still show some checker or softness.
- 2x needs about 1.5 GB of free disk space while it runs.

## Licence

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE).

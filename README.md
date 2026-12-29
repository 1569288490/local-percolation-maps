# Exact multiscale maps of local percolation in 3D images

**Version 1.0.1** · [Source repository](https://github.com/1569288490/local-percolation-maps) · Supplementary material S1

**Reusing slice interfaces for exact multiscale maps of local percolation in 3D images**

Shi'ao Zhu, Shilong Liu and Weidong Xiang. School of Intelligent Manufacturing, Zhanjiang University of Science and Technology, China.

S1 contains the implementation, experiment records, derived percolation maps, input specifications, checksums and analysis scripts. The original micro-CT images are available separately from the providers listed below. A bit in an output map indicates whether a window spans in the tested direction. It does not identify a pore voxel.

## Archived version

Version 1.0.1 updates release metadata and documentation for archiving. All Python scripts, experiment records and derived maps are byte-for-byte identical to version 1.0.0. When using a repository archive, first enter the directory containing this README. The S1.zip release attachment and repository snapshot contain the same files, although their ZIP structure and compressed sizes can differ. Run verify.py to compare the files with SHA256SUMS.

## Reanalyze the results offline

Run from a freshly extracted directory with Python 3.10 or later and assertions enabled. The first two commands use only the standard library. Verify the package before generating additional files.

    python verify.py
    python tables.py

The first command checks the manifest. The second reconstructs Table 1 cohort counts and reports the prescribed supplementary crops, recomputes Tables 2–9, and checks the planned tests. Input dimensions, voxel units and crop bounds are specifications. Timings are observations. Absolute timings depend on hardware and system load.

The following commands assume Python 3.10 in an isolated environment. Install dependencies once. The figure scripts used Times New Roman. Retain the directory structure. Do not extract records/decisions.zip separately.

    python -m pip install -r requirements.txt
    cd code
    python from_maps.py
    python pairs.py
    python figs123.py
    python fig24.py
    python graph_test.py
    python replay.py

The first two analyses regenerate results24.csv and pairs.csv from the derived maps. Compare their rows to the files in records. figs123.py generates interface, fig1 and pair (Figs. 1–3). fig24.py generates sensitivity (Fig. 4). graph_test.py enumerates three-slice graphs. replay.py checks all positions and eight window sizes on a seeded 8³ mask against direct SciPy labeling for TJ, TX, AX, J′ and X′. The first run includes Numba compilation. The pilot script compare.py also requires requirements-pilot.txt. No external software or binary libraries are bundled.

## Recompute maps from original volumes

The measurements used Windows, Python 3.10.11 and a Ryzen 7 9700X. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before starting Python. Run commands sequentially from code in a fresh copy. Some drivers resume from existing logs or overwrite scratch maps. Keep records unchanged. The Windows-specific memory fields are unavailable on other platforms. A single-threaded benchmark differs from the independent validation jobs, which can run concurrently.

1. [Imperial College London, Micro-CT Images and Networks](https://www.imperial.ac.uk/earth-science/research/research-groups/pore-scale-modelling/micro-ct-images-and-networks/). Download the 2007 and 2015 collections as ImagesICPSC2007.zip and ImagesICPSC2015.zip. Run **python rocks.py**. The script verifies the two archive hashes, decodes zero as pore, takes central 128³ regions and packs the three orientations. See records/input.csv. Ketton uses the published 0.132 reference value at 3.00 µm (Liu et al., https://doi.org/10.1029/2026JB035021). records/doi.csv is a crosswalk to related Figshare entries. The exact inputs were the two collection archives. Repackaging can change archive hashes.
2. [Grosmont VSG from the Digital Rock Physics Benchmarks](https://github.com/fkrzikalla/drp-benchmarks). Place grosmont-vsg.gz in code. Run **python data.py 2 512**. The test takes the first 512 voxels per axis. The source digest is in prepare.py.
3. [Neumann R, Andreeta M, Lucas-Oliveira E (2020), 11 Sandstones: raw, filtered and segmented data](https://doi.org/10.17612/F4H1-W124), Digital Porous Media Portal, [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/). Run **python fetch24.py 128** with curl and server support for multiple byte ranges. Names are BanderaBrown, BanderaGray, CastleGate, Kirby, Leopard and Parker. If range retrieval is unavailable, download each NAME_2d25um_binary.raw from [DRP-317](https://digitalporousmedia.org/datasets/317---2025-02/), then run **python local_crops.py**. Read the 1,000³ uint8 array in C order, select [436,564) on each axis and convert zero to Boolean pore. records/provenance_*.json provides catalog, raw crop and per-plane SHA-256 values. HTTP multipart boundaries can vary.

After preparing any of the central crops, run **python replay.py C1 S1** or **python replay.py BanderaBrown Parker** with the available names. Each argument compares AX and X′ to 27 archived map digests. See input.csv for the full list of original names.

## Experiments and data dictionary

- **Main comparison.** Run confirm.py, groups.py and edges.py in sequence for Tables 2–3. The four size sets contain 1, 3, 5 and 9 sides. Each sample contributes equally to the median. The three planned sign tests use the 14 main images. Two compare AX against TJ and CCseed at nine sizes. The third compares the AX saving over TJ at nine versus one size. Use one-sided exact tests without ties and Holm correction. records/confirm.md and plan24.md preserve the local plans in Chinese. These were internal records without public preregistration. The additional comparisons were kept separate.
- **Controls.** Run benchmark.py and forest_test.py for Table 4. J* and X* denote J′ and X′. In the JSON lines, rep = −1 means warm-up and −2 means an untimed counting pass. Entries with rep >= 0 are measured. Time is in seconds. For Table 5, run compare.py with PoreSpy installed. all_column.py independently checks the 14 main images using cc3d. Run stress.py for capacity tests. Run extra.py for the 256³ regions and run.py without arguments for Grosmont (Table 6). audit.py uses the original and Grosmont inputs. After preparing the large volumes, compare.py --large-samples adds direct sampled PoreSpy checks.
- **Window pairing.** In pairs.csv, n01 and n10 are gains and losses between sides 32 and 64 (Table 7). Each origin of the larger window is paired with the same origin or shifted by 16 voxels per axis for the smaller window. Cancellation is twice the smaller count divided by the number of pairs in percentage points.
- **Perturbations and transfer.** Run trial.py old and then trial.py new BanderaBrown BanderaGray CastleGate Kirby Leopard Parker. Use measure.py to summarize new outputs, independent.py for the external column check and independent.py S4_erode for the eroded S4 check. Run fields.py followed by fieldstats.py for the exploratory spatial experiment. results24.csv contains 14 × 5 original conditions and six external controls. Base is the unchanged mask. Minus and plus remove or add interface voxels. Erode and dilate change a full layer. flip_pct compares a mask with its original. center_pct compares window sizes within a mask. The 280 exploratory realizations are represented by seeds, hashes, checks and counts in records/fields.
- **Map archive.** records/decisions.zip holds 2,052 central maps (76 × 27) indexed by records/maps/*.json and 108 larger-region maps (4 × 27) indexed by records/maps19.csv and extra_maps.csv. Original central maps appear only once. For axis d in 0, 1, 2, the stored coordinate order is ((d+2) mod 3, (d+1) mod 3, d). For q = n − w + 1, read q × q × ceil(q/8) bytes, unpack most significant bit first on the last axis and discard trailing padding beyond q. Compare the packed bytes to the recorded digest. Do not add overlapping decisions as independent samples.

## Citation and reuse

Please cite this release using CITATION.cff and acknowledge the source data providers. The MIT license covers original software only. See RIGHTS.md for the separate terms applying to supporting records and source materials. The versioned GitHub release contains S1.zip. Use a fresh extraction for reproducibility checks.

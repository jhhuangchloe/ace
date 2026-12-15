# Which BLASTNet dataset to add to the video PMD model

Research brief, 2026-11-25. Research only: I downloaded no data and changed no model code.

**Recommendation: FireBench wildfire LES, the planes 1.5 m and 10 m above ground** ([BLASTNet page](https://blastnet.github.io/firebench_wildfire_les), Wang et al., [arXiv:2406.08589](https://arxiv.org/abs/2406.08589), Int. J. Wildland Fire, [doi:10.1071/WF24097](https://doi.org/10.1071/WF24097)).

**Runner-up: the high-pressure transcritical CO2 channel-flow DNS** ([BLASTNet page](https://blastnet.github.io/hp_transcritical_channel_flow), [doi:10.1063/5.0296855](https://doi.org/10.1063/5.0296855)).

FireBench is the only BLASTNet dataset that is itself atmospheric:
- It is a surface-layer LES with Coriolis forcing.
- It stores near-surface wind at 10 m and temperature fields near the ground.
- It provides 2D horizontal planes, laterally periodic.
- Each of its 117 cases is a 150-frame time series at 1 s spacing.
- Mean advection is 0.5–2.5 coarse cells per frame, about the same as our 25 km / 3 h data (~1 coarse cell per frame).

The catch is that BLASTNet does not document the FireBench file layout or variable list. The first step is therefore a file listing plus a 42 GB pilot download (see §5). If the pilot shows the planes are not the 150-frame time series the paper describes, fall back to the CO2 channel. Its metadata I checked directly, and it gives ~750 consecutive frames per case for ~30 GB.

## Update 2026-11-26: the data, downloaded from the original source

The FireBench AGL planes are public in Google's bucket `gs://firebench/agl/v2024.04/u{6,8,…,22}/ramp{0,2.5,…,30}/fire.zarr`, so **no Kaggle account is needed**. This copy has more in it than the BLASTNet description, and some details differ from §5 below. Wherever they disagree, this section supersedes §5:

| | Fact (read from the zarr metadata) |
|---|---|
| Cases | 117 = 9 wind folders × 13 slopes. Folder `u{N}` has U(10 m) ≈ N/2 m/s near the inlet: measured 3.1, 7.1 and 11.1 m/s for u6, u14 and u22 |
| Dims | `(zag, t, x, y)` float32. zag = 0, 1.5, 3, 5, 10 m above ground. x = 0–1527 m streamwise (1528 pts; inflow/outflow). y = 0–251 m lateral (252 pts, periodic, no ghost points). 1 m spacing |
| Time | t in ms, every 1 s. **110 cases have 151 frames (250–400 s); 7 cases have 551 frames (250–800 s)**: u6/ramp0, u6/ramp15, u6/ramp30, u14/ramp0, u14/ramp15, u18/ramp0, u22/ramp0 |
| Variables | u, v, w, theta, rho, T_s (solid/fuel temperature: 283 K background, ~1000 K at the fire front), rho_f (fuel density). There is no pressure |
| Size | Source 15.7 GB per long case (compressed). The local copy is ~14 GB per long case and ~3.8 GB per short case, **≈ 525 GB in total** |

- **Download:** `download_firebench.py` (in this folder) copies each case losslessly into `/data/pmd/firebench/agl_v2024.04/u{N}/ramp{S}.zarr`.
  - Chunks are `(1, 25, 1528, 252)`, so a case is ~750 files instead of ~38,600.
  - Each case is spot-checked against the source before it is renamed from `.partial`.
  - The run is in tmux session `firebench`, with logs in `/data/pmd/firebench/download_*.log`. Re-running resumes.
- **What this changes in §5:**
  - The fine grid can stay at native 1 m. Take **lateral patches of 240 (60 coarse) out of the periodic 252 (63 coarse)**, the same way climate patches take a window of longitude, so no Fourier resampling is needed.
  - Streamwise, crop to 1528 → 1524 or simply patch (coarse 382).

---

## 1. What PMD needs (from the code)

| Property | Value in this repo | Source |
|---|---|---|
| Task | Space-time super-resolution: 2 coarse endpoint frames in, 9-frame fine trajectory out (temporal interpolation plus 4x spatial downscaling) | `video_train*.yaml`: `endpoints_observed: false`, `coarse_endpoints_only: true`, `two_block: true`; `fme/downscaling/video_models.py` docstring |
| Decomposition | Two blocks: `r` is the coarse temporal residual, pinned to 0 at both endpoints (Brownian-bridge or OU kernel); `d` is the fine-detail residual in null(D). Exact consistency `D(x_f) = I + r`, where D is a 4x4 box mean | `fme/downscaling/twoblock.py` |
| Baseline `I(tau)` | Linear interpolation of coarse endpoints, bicubic, or the frozen V3 learned baseline, optionally with a PRMSL vortex-shift blend | `video_models.py`, `v3_baseline.py`, `vortex_shift.py` |
| Channels | 5 surface fields: u10, v10, PRMSL, PRATEsfc (log1p), T2m. Each has its own normalization and `r_sigma_data` / `d_sigma_data` | `video_train_ou_vortex.yaml` |
| Grid | Lat/lon, 25 km fine and 100 km coarse (factor 4). Training patches are 44x72 coarse, 176x288 fine. Latitude must stay within [-88, 88] | `coarse_patch_extent_*`; `data/config.py::enforce_lat_bounds` |
| Dimensionality | 2D x time, tensors `(B, C, T, H, W)`, no vertical | `fme/downscaling/modules/video_modules.py` |
| Time | `n_timesteps: 9` consecutive saved steps (3 h, so a 24 h clip). Frame times are rescaled to [0, 1], so the physical Δt never enters the model | `PairedDataLoaderConfig.build_video` |
| Boundaries | `PeriodicConv3d`: periodic in W (lon), zero-padded in H (lat). Training patches narrower than the globe already wrap their edges, so a non-periodic W is not a blocker | `video_modules.py:92` |
| Extra conditioning | cBottle `CalendarEmbedding` of `day_of_year` and `second_of_day`, shifted by longitude into local solar time | `video_modules.py:53`, `data/time_encoding.py` |
| Data format | Fine and coarse xarray stores (zarr) read by `XarrayDataConfig`. The last two dims must be lat and lon (`LatLonCoordinates`), there must be a decodable `time` coordinate with a regular step (`_get_timestep`), and clip start times must match between fine and coarse. Separate entries in the `fine:` / `coarse:` lists are concatenated as separate datasets, so clips never cross from one store into the next | `fme/core/dataset/utils.py`, `fme/core/dataset/xarray.py`, `fme/core/dataset/concat.py`, `data/config.py::build_video` |
| Memory | UNet with 128 base channels, `channel_mult [1,2,2,2,2]` (fine H and W must be divisible by 16), attention at levels 3–4. Peak is ~38 GB at 1 sample/GPU for 9x176x288 with V3; 2 per GPU needs ~75 GB | header of `video_train_ou_vortex.yaml` |

What this means for the choice:
1. We need **≥ 9 consecutive, evenly spaced frames** per trajectory, and many such clips.
2. The data should be **2D horizontal fields**, or cheap to slice into them, on a uniform grid divisible by 4 (and by 16 at the fine level).
3. **About 5 physical channels** should map onto the five model slots, ideally including an intermittent, positive "precipitation-like" field.
4. Clips should have **moderate advection per frame**. Our data moves about 1 coarse cell per frame. If structures jump many cells between frames, the `r` block's linear-interpolation baseline is meaningless.
5. Climate-only machinery does not transfer: the V3 checkpoint, the vortex shift and the calendar embedding. A new dataset uses the plain two-block model with a linear or bicubic baseline.

## 2. The BLASTNet collection

- BLASTNet is a CC BY-NC-SA 4.0 collection of reacting and non-reacting flow simulations hosted on Kaggle ([datasets](https://blastnet.github.io/datasets), [pub](https://blastnet.github.io/pub)).
- The current release is **v3.0** (Zenodo [10.5281/zenodo.21348075](https://doi.org/10.5281/zenodo.21348075)). Its [batch download script](https://blastnet.github.io/assets/bash/batch_download_v3.0.sh) lists 301 Kaggle datasets totalling about **25 TB**.
- Earlier releases:
  - BLASTNet 1.0: 110 samples, 10 configurations, 225 GB (Chung et al., 2022, *AECS*, [doi:10.1016/j.jaecs.2022.100087](https://doi.org/10.1016/j.jaecs.2022.100087)).
  - BLASTNet 2.0: 744 samples, 34 configurations, 2.2 TB (Chung et al., 2023, NeurIPS D&B, [arXiv:2309.13457](https://arxiv.org/abs/2309.13457)).
- **File format:** one little-endian float32 `.dat` file per variable per snapshot (`data/<VAR_unit>_id<NNN>.dat`), with grid files `grid/{X,Y,Z}_m.dat` and an `info.json`. The `global` block of `info.json` holds `Nxyz`, `snapshots`, `variables` and `bc`; the `local` list holds per-snapshot times and filenames.
  - Read a file with `np.fromfile(f, '<f4').reshape(Nx, Ny[, Nz])` ([arXiv §3.1/D.1](https://arxiv.org/html/2309.13457v3), [kaggle_tutorials](https://github.com/blastnet/kaggle_tutorials)).
  - Download with `kaggle datasets download -d <slug> --unzip` ([tutorial](https://blastnet.github.io/tutorial)).

### 2.1 Inventory (27 dataset pages)

TR = time-resolved (consecutive frames at a fixed spacing). Sizes marked ≈ are my estimate (vars × points × 4 B), not a stated figure.

| # | Dataset (page) | Physics | Grid / dims | Variables | Snapshots, Δt | Size |
|---|---|---|---|---|---|---|
| 1 | [blastnet_momentum](https://blastnet.github.io/blastnet_momentum) | 3D SR benchmark (Momentum128) | 2000 cubes of 128³ (train/val/test 1382/173/173, plus 144 and 128 OOD) | ρ,u,v,w | not a time series | 67–75 GB |
| 2 | [ch4air_forced_hit_flame](https://blastnet.github.io/ch4air_forced_hit_flame) | CH4-air flame in forced HIT | 257×257×4097 | 6 + 21 species | 1 | 30 GB |
| 3 | [compressible_inert_ch4o2_hit](https://blastnet.github.io/compressible_inert_ch4o2_hit) | decaying compressible HIT, inert | 129³ periodic | u,v,w,p,T,ρ,Y | **98 TR**, Δt≈3.2e-7 s | 6 GB |
| 4 | [decaying_hit](https://blastnet.github.io/decaying_hit) | low-Mach decaying HIT | 2040²×2048 | u,v,w,(p) | 20, uneven | 120 GB / snapshot |
| 5 | [diluted…h2air_lifted_flame](https://blastnet.github.io/diluted_partially_premixed_h2air_lifted_flame) | **2D** lifted H2 jet flame (8 reacting, 2 inert, Re 5k–11k) | **1600×2000, 2D**, inflow/outflow | ρ,u,v,p,T + 2 or 8 species | **201 TR**, Δt=5 µs | ≈18–33 GB / case (not stated) |
| 6 | [diluted…lifted_slot_flame](https://blastnet.github.io/diluted_partially_premixed_h2air_lifted_slot_flame) | lifted H2 slot flame | 2000×1600×400 | 6 + 9 | 1 | 93 GB |
| 7 | [dispersive_shock_waves](https://blastnet.github.io/dispersive_shock_waves) | **2D** KP-II shallow-water dispersive shocks, laminar | **8192×2048, 2D** | u only | **1220–2201 TR**, Δt=0.1–0.18 | ≈82–147 GB / case (not stated) |
| 8 | [firebench_wildfire_les](https://blastnet.github.io/firebench_wildfire_les) | **wildfire LES in the atmospheric surface layer**, 117 cases | **2D planes at 1.5 m and 10 m AGL, 900×252** | not listed (paper: wind, θ, O2, fuel, solid T) | not listed (paper: **150 at 1 s**) | 42–68 GB per wind speed (13 cases each) |
| 9 | [forced_hit_passive_scalars](https://blastnet.github.io/forced_hit_passive_scalars) | forced HIT + 3 scalars | 2048³, 4096³ | u,v,w,p + 3 | 1 per Re | 225 GB / 1.8 TB |
| 10 | [forced_hit_re433](https://blastnet.github.io/forced_hit_re433) | JHTDB forced HIT | 1024³ | u,v,w,p | 20 consecutive (seq) | 321 GB per seq set |
| 11 | [forced_mhdhit](https://blastnet.github.io/forced_mhdhit) | JHTDB MHD | 1024³ | u,v,w,p,A | 20 consecutive | 561 GB |
| 12 | [h2ch4_turbulent_jet_flows](https://blastnet.github.io/h2ch4_turbulent_jet_flows) | H2/CH4 jet flames | ~1800×640² | 6 + 16 | 5 per case | 490–878 GB / case |
| 13 | [hp_transcritical_channel_flow](https://blastnet.github.io/hp_transcritical_channel_flow) | **transcritical CO2 channel**, 6 cases | 98×130×98 (96×128×96 + ghosts), periodic x,z | ρ,u,v,w,P,T,μ,κ,cp | **707–827 TR**, Δt=25 µs = 1/50 flow-through | 30–35 GB / case |
| 14 | [laminar_spray_flame_jet_fuel](https://blastnet.github.io/laminar_spray_flame_jet_fuel) | laminar counterflow spray | 250×200×10 | 5 + 51 | not stated | 10–20 GB / case |
| 15 | [nh3h2air_premixed_slot_flame](https://blastnet.github.io/nh3h2air_premixed_slot_flame) | NH3-H2 slot flame | 2191×627×314 | 6 + 15 | 10 total | 257 GB |
| 16 | [nonreacting_N2_channel_flow](https://blastnet.github.io/nonreacting_N2_channel_flow) | transcritical N2 channel | 385×257×385 | ρ,u,v,w,p,T | 3 per case | 93 GB |
| 17 | [nonreacting_channel_flow_re1000](https://blastnet.github.io/nonreacting_channel_flow_re1000) | JHTDB channel Reτ 1000 | 2048×512×1536 | u,v,w,p | 20 consecutive | 481 GB (seq) |
| 18 | [nonreacting_channel_flow_re544](https://blastnet.github.io/nonreacting_channel_flow_re544) | channel Reτ 544 | 1536×384×1024 | u,v,w,p | **510 TR**, Δt=0.05 | **4.5 TB** (25 parts of ~21 frames) |
| 19 | [passive_scalar_hit](https://blastnet.github.io/passive_scalar_hit) | forced HIT + scalar | 512³–2048³ | u,v,w,ξ | 1–11 | 25–137 GB |
| 20 | [premixdflame_nh3h2air_quenching](https://blastnet.github.io/premixdflame_nh3h2air_quenching) | flame–wall quenching | ~2048×513×256 | 6 + 5 | 8–12, uneven | 85–181 GB |
| 21 | [premixed_flame_wall_interaction_ch4air](https://blastnet.github.io/premixed_flame_wall_interaction_ch4air) | CH4 V-flame at a wall | 1001×251×251 | 6 + 23 | 12 | 89 GB |
| 22 | [premixed_slot_flame_h2air](https://blastnet.github.io/premixed_slot_flame_h2air) | H2 slot flames | up to 1041×641×321 | 6 + 9 | 5 per case | 11–45 GB / case |
| 23 | [rayleigh_benard_convection](https://blastnet.github.io/rayleigh_benard_convection) | RBC, Ra 1e5–1e9 | 2049²×1025, periodic x,y | u,v,w,p,T | 20 per case, Δt = 20–50 free-fall units | 1.44 TB / case |
| 24 | [supercritical_hit_dns](https://blastnet.github.io/supercritical_hit_dns) | supercritical CO2 HIT | 194³–1410³ | 9 | 709 / 40 / 12 / 4 ("weak temporal correlation") | 174–376 GB |
| 25 | [transition_boundary_layer](https://blastnet.github.io/transition_boundary_layer) | JHTDB transitional BL | 3320×224×2048 | u,v,w,p | 20 consecutive | 561 GB |
| 26 | [turbulent_round_jet_premixed_ch4air](https://blastnet.github.io/turbulent_round_jet_premixed_ch4air) | CH4 round jets | ~1800×720² | 6 + 6 / 14 | 1 | 52–58 GB |
| 27 | [vitiated_h2air_flame](https://blastnet.github.io/vitiated_h2air_flame) | freely propagating H2 flames, 22 cases | up to 2816×256² | 6 + 9 | 9–60 TR | 32–118 GB / case |

How the facts were checked:
- I checked directly against the `info.json` files: #5 (Nxyz [1600, 2000], 201 snapshots, `time-step snapshot [s]` 5e-6, variables), #7 (Nxyz [8192, 2048], 1220 snapshots, `u_m` only, slip-wall/inflow-outflow BCs), and #13 (707–827 snapshots at 2.5e-5 s; cases c3 and c6 have one gap each, of 0.55 ms and 1.9 ms).
- I checked the FireBench snapshot count, Δt and domain against the paper PDF (see §3).
- The other rows come from the dataset pages, as collected by a survey subagent.

Datasets with fewer than 9 consecutive frames (#2, 6, 9, 12, 14–16, 19–22, 26) cannot supply a single training clip, so I excluded them. The 20-frame JHTDB-style sets (#10, 11, 17, 25) and RBC (#23) give at most 12 overlapping clips per 300 GB–1.4 TB download, so they are excluded on cost.

## 3. Scoring

Criteria are scored 1–5:
- **A** (25%): physical and statistical similarity to near-surface atmospheric fields.
- **B** (30%): temporal suitability: enough ≥ 9-frame TR clips, and advection per frame comparable to ~1 coarse cell.
- **C** (20%): fit to the 2D lat/lon, 5-channel grid.
- **D** (15%): download size versus practical storage.
- **E** (10%): loader effort and how well the format is documented.

| Candidate | A | B | C | D | E | Weighted |
|---|---|---|---|---|---|---|
| **#8 FireBench planes** | 5 | 4 | 4 | 4 | 3 | **4.15** |
| **#13 CO2 transcritical channel** | 3 | 5 | 3 | 5 | 5 | **4.10** |
| #7 KP-II dispersive shocks | 2 | 5 | 3 | 2 | 5 | 3.40 |
| #5 2D lifted H2 jet flame | 2 | 3 | 5 | 3 | 5 | 3.35 |
| #18 channel Reτ 544 | 3 | 4 | 4 | 1 | 4 | 3.30 |
| #3 inert CH4/O2 HIT | 2 | 3 | 3 | 5 | 5 | 3.25 |
| #24 supercritical HIT Re30 | 2 | 3 | 3 | 3 | 5 | 2.95 |
| #23 Rayleigh–Bénard | 4 | 2 | 3 | 1 | 4 | 2.75 |
| #10/#17/#25 JHTDB 20-frame sets | 2–3 | 2 | 3 | 1 | 4 | ≈2.4 |

The scores are my judgement. The top two are within noise of each other, so the choice between them rests on the reasons below, not on the 0.05 margin.

### Why FireBench (#8)

- **Physics (A=5).** FireBench is an LES of the atmospheric surface layer: Favre-filtered mass, momentum, oxygen and potential-temperature equations, with buoyancy, vegetation drag and a **Coriolis term** ([BLASTNet page](https://blastnet.github.io/firebench_wildfire_les)).
  - Inflow turbulence comes from a precursor simulation rescaled to a target **U10 of 2–10 m/s** ([arXiv:2406.08589](https://arxiv.org/abs/2406.08589), Computational Setup).
  - BLASTNet extracts horizontal planes at **1.5 m and 10 m above ground**, which correspond to our T2m and u10/v10 heights.
  - The fire front is a localized, intermittent, positive, heavy-tailed heat and consumption field. It is the closest analog in the collection to PRATEsfc, which we model in log1p space.
- **Time (B=4).**
  - Each of the 117 simulations "consists of **150 snapshots** starting from the point of ignition, with a granularity of **1 s**" (paper, Computational Setup).
  - The mesh is 1 m in the horizontal (1500×250×1800 m domain, 1.0×1.0×0.5 m cells). At U10 = 2–10 m/s, structures move 2–10 fine cells per frame, or 0.5–2.5 coarse cells after a 4x coarsening. Our 25 km / 3 h data moves ~1 coarse cell per frame, so the interpolation problem the `r` block faces is of the same difficulty.
  - Each case-plane gives 142 overlapping 9-frame clips (16 non-overlapping), about 1,900 independent clips per height over all cases.
  - It loses a point because the series is non-stationary (ignition, then spread) and short.
- **Grid (C=4).**
  - The planes are natively 2D and uniform, 900×252, with the streamwise axis mapping to H and the periodic lateral axis mapping to W.
  - Lateral periodicity ("periodic boundary conditions are used in lateral directions", paper) matches `PeriodicConv3d`'s periodic W exactly. The inflow/outflow streamwise axis matches the zero-padded H.
  - It loses a point because 252 is not divisible by 16 (see the resampling step in §5) and because the stored variable list is unconfirmed.
- **Size (D=4).**
  - Sizes are 42–68 GB per wind-speed bundle (13 slopes each), ~431 GB for all 117 cases (68+42×6+60+51).
  - Only one bundle (42 GB) is needed for a pilot.
- **Effort (E=3).**
  - BLASTNet lists neither variables nor snapshot counts for FireBench, and I found no `info.json` for it.
  - The Kaggle pages need a login.
  - The format has to be confirmed by listing files before committing (§5, step 0).

### Why the CO2 channel (#13) is the runner-up

- **Pros:**
  - It has the best time series in the collection relative to its size: **707–827 consecutive snapshots per case at Δt = 25 µs**, which is 50 per flow-through, over 15 flow-throughs, for 6 cases. I checked this in `info.json`.
  - At the bulk velocity, structures move ~1.9 fine (~0.5 coarse) cells per frame, again close to our regime.
  - Wall-parallel x–z planes are uniform and periodic in both directions, which makes them clean 2D fields.
  - Each case is only 30–35 GB, and the format is fully documented.
  - The physics is wall-bounded shear turbulence with strong heat transfer and pseudo-boiling density jumps, analogous to the surface layer with sharp, non-Gaussian fronts. Its 9 variables include u, w, P, T and ρ.
- **Cons:**
  - It is laboratory-scale, low-Reynolds turbulence (Re_b 1460–2120).
  - The horizontal planes are only **96×96**, so 4x SR starts from 24×24 coarse with a narrow range of scales.
  - It is 3D, so the planes must be sliced out.
  - Cases c3 and c6 each have one time gap, so clips must not cross it.
- **When to choose it instead:** if the FireBench pilot fails, or if what you need is a cheap, fully documented, long-time-series stress test of the temporal kernels (`r_kernel`, OU lengths) rather than a physically closer second domain.

### Why not the others

- **#5 (2D H2 jet):**
  - It is natively 2D and well documented.
  - At 5 µs spacing the jet core (231–340 m/s on a 15 µm grid) moves **~80–110 fine cells per frame**, far outside the regime where linear-in-time coarse interpolation is a sensible `r` baseline.
  - It is a combustion jet with inflow/outflow on mm scales.
- **#7 (KP-II):**
  - It has very long, laminar, deterministic series of a **single** variable, which gives a generative model little to learn.
  - It does not populate 5 channels.
  - It needs ≈82–147 GB per case.
- **#18 (Reτ 544 channel):**
  - It would be ideal on physics and resolution (1536×1024 periodic planes, 510 TR frames).
  - It is 4.5 TB, and each ~200 GB part holds only ~21 frames.
- **#3 (inert HIT):**
  - At 6 GB it is the cheapest option and is fine as a pipeline **smoke test**.
  - It is 3D isotropic turbulence that decays over its 98 frames, so its slices are statistically unlike quasi-2D atmospheric fields.
- **#1 (Momentum128):** not a time series, so it is irrelevant to the video component.

## 4. Caveats that apply to any BLASTNet dataset

1. **License.** CC BY-NC-SA 4.0 is non-commercial and share-alike. Research use is fine. Any redistributed derived dataset, such as our converted zarr, must carry the same license. Check with the team whether model weights trained on it can be released under our usual terms. BLASTNet does not restate a separate FireBench license; the original data sits on a Google Cloud bucket (`console.cloud.google.com/storage/browser/firebench`, cited in the paper).
2. **Climate-only components must be off:**
   - no `v3_baseline_checkpoint` (V3 was trained on X-SHiELD channels);
   - `vortex_shift_baseline: false` (it is PRMSL-specific);
   - linear or bicubic two-block baseline;
   - a fresh normalization;
   - re-calibrated `r_sigma_data_by_channel` / `d_sigma_data_by_channel` and OU lengths (the same scripts as `scripts/v3_baseline/r_statistics.py` and `fit_r_kernel.py`, or `scripts/video_pmd_eval/residual_calibration_diagnostic.py`).
3. **Calendar embedding.** The UNet always adds `CalendarEmbedding(day_of_year, second_of_day, lon)`.
   - Give the data its **true 1 s timestamps** and a pseudo-longitude span well under 1°. A 9-frame clip then spans 8 s, and the longitude shift is under 240 s of "solar time", so the features are effectively constant and carry no spurious signal.
   - A cleaner fix is a config flag that zeroes the embedding. That is a code change and out of scope here.
4. **Pseudo lat/lon coordinates.** `LatLonCoordinates` and any cos(lat) area weighting require degree coordinates.
   - Use a narrow band at the equator, e.g. Δ = 0.001° per fine cell, so the weights are uniform to 1e-7.
   - Build the coarse coordinates as the means of each 4×4 block so `adjust_fine_coord_range` aligns them.
5. **Mixing with X-SHiELD in one model.** The channel slots carry different physics, so the per-channel `r_sigma`/`d_sigma` and normalization would conflict. Train or fine-tune a separate PMD instance on BLASTNet data. Treat cross-domain transfer (pretrain on one, fine-tune on the other) as the experiment, not joint training.

## 5. Ingestion sketch for FireBench

**Step 0: list files before downloading.** This needs a Kaggle API token in `~/.kaggle/kaggle.json`:
```bash
kaggle datasets files blastnet/firebench-u10-3
```
Confirm: the variable list per plane; 150 frames per case at 1 s; the plane shape (900×252, and whether 252 = 250 + 2 ghost points); which axis is streamwise; the per-case directory layout and `info.json` (if any).

**Step 1: pilot download** of one wind speed, 13 slopes, 42 GB:
```bash
kaggle datasets download -d blastnet/firebench-u10-3 --unzip -p /data/pmd/blastnet/firebench/raw/u10-3
```
The full set is the nine slugs `blastnet/firebench-u10-{2..10}` (68, 42, 42, 42, 42, 42, 60, 42, 51 GB, ≈431 GB raw), per [firebench.sh](https://blastnet.github.io/assets/bash/sub/firebench.sh). Check free space on `/data` first; `df` on it hung from this session.

**Step 2: convert each (case, height) to a fine and a coarse zarr store.** This is a small script under `scripts/`, not model code.
1. Read each frame with `np.fromfile(path, '<f4').reshape(900, 252)`. Strip ghost points if present, giving the streamwise × lateral shape.
2. **H (lat slot) = streamwise.** Crop 900 → **896** (= 56·16; coarse 224).
3. **W (lon slot) = lateral, periodic.** Strip to the 250 physical points, then **Fourier-resample to 256**. This is exact for periodic data, and 256 = 16·16 (coarse 64). The alternative is to crop to 240, which breaks the periodic wrap.
4. **Coarse = 4×4 box mean**, exactly `twoblock.conservative_downsample`, so the coarse/fine consistency the two-block model enforces holds for the data by construction.
5. **Channels:** keep the five slots in the same order so the existing config templates still apply. The table below is provisional until step 0 confirms the stored variables.

| Model slot | FireBench field | Note |
|---|---|---|
| `eastward_wind_at_ten_meters` | streamwise u at 10 m | |
| `northward_wind_at_ten_meters` | lateral v at 10 m | |
| `PRMSL` | θ at 10 m (or w at 10 m) | no pressure stored per the paper's variable list |
| `PRATEsfc` | fire-activity field: solid temperature excess T_s − T_amb, or O2 deficit 1 − Y_O/Y_O,∞ | positive and intermittent; keep `log_transform_channels` |
| `air_temperature_at_two_meters` | θ (or T) at 1.5 m | |

   Renaming the variables (or setting `out_names`) to the FireBench names is cleaner. Reusing the slot names only saves config edits.
6. **Coordinates:**
   - fine lat_i = (i − 447.5)·0.001°, lon_j = (j + 0.5)·0.001°;
   - coarse = means of each 4×4 block;
   - `time` = a fixed epoch plus k·1 s, regular, as `_get_timestep` requires.
7. **One store per case.** List each case as a separate entry under `fine:` / `coarse:`. Separate entries are concatenated as separate datasets, so 9-frame clips never span two fires.

**Step 3: splits by case, not by time.** For example:
- **Train:** U10 ∈ {2, 3, 4, 6, 7, 8, 10} m/s, all slopes.
- **Val/test:** U10 ∈ {5, 9} m/s. This is interpolation in forcing. Optionally hold out 30° slopes for an extrapolation test.

**Step 4: model config.**
- Start from `video_train.yaml` with `two_block: true` and the linear (or `two_block_spatial_upsample: bicubic`) baseline. Use `r_kernel: brownian_bridge` for the first run, then fit OU lengths.
- Remove the V3 and vortex keys.
- Use `coarse_patch_extent_lat: 56` and `coarse_patch_extent_lon: 64` (full periodic width). That gives fine patches of 224×256, 1.13× today's 176×288 pixels per frame. Without V3 this should fit at 1–2 samples per 80 GB GPU.
- Recompute normalization and per-channel σ_data.

**Storage after conversion** (5 channels, float32): 150 × 896 × 256 × 4 B × 5 ≈ **0.69 GB per case** fine plus 0.04 GB coarse.
- All 117 cases: **≈ 85 GB**.
- The pilot bundle: ≈ 9.5 GB.
- After conversion the raw downloads can be deleted.

### Runner-up ingestion (CO2 channel, if the pilot fails)

1. Download: `kaggle datasets download -d blastnet/hp-transcritical-channel-dns-c1 --unzip` (~30–35 GB per case; 6 cases, c1–c6).
2. Read: `np.fromfile(f,'<f4').reshape(98,130,98)` → strip ghost cells → 96×128×96.
3. Take wall-parallel x–z planes at a few wall-normal indices (e.g. y⁺ ≈ 15, 50 and the centreline, per wall). Each plane is 96×96 and periodic in both directions; x maps to H and z to W. Coarse is the 4×4 box mean (24×24).
4. Channels: u → u slot, w → v slot, P → PRMSL slot, |v| or ρ′ → intermittent slot, T → T2m slot.
5. Time: Δt = 25 µs. Split c3 and c6 at their gaps into two stores each.
6. Size after conversion: ≈ 750 frames × 96² × 4 B × 5 ch ≈ 0.14 GB per plane per case.

## 6. Limitations of this brief

- I verified the FireBench snapshot count, spacing, domain, resolution and boundary conditions in the arXiv v2 paper text. The **contents of the BLASTNet 2D-plane extract** (variables, frame count, ghost points) are not documented anywhere I could reach, which is why step 0 comes first.
- Kaggle pages render with JavaScript and need a login, so I could not check per-file sizes there. The sizes come from the BLASTNet pages.
- The advection-per-frame figures are order-of-magnitude estimates from bulk or forcing velocities, not measured from data.
- The scores in §3 are a judgement on the stated criteria, not a measured benchmark. The deciding experiment is a one-bundle pilot: train the plain two-block model and compare its interior-frame CRPS against the linear baseline, as for X-SHiELD.
- AI disclosure: this brief was compiled with AI research assistance (Claude Code). A survey subagent read the BLASTNet pages and metadata; I spot-checked the key facts against the `info.json` files and the FireBench paper.

## References

- Chung, W. T., Jung, K. S., Chen, J. H., & Ihme, M. (2022). BLASTNet: A call for community-involved big data in combustion machine learning. *Applications in Energy and Combustion Science, 12*, 100087. https://doi.org/10.1016/j.jaecs.2022.100087
- Chung, W. T., et al. (2023). Turbulence in focus: Benchmarking scaling behavior of 3D volumetric super-resolution with BLASTNet 2.0 data. *NeurIPS 36, Datasets and Benchmarks Track*. https://arxiv.org/abs/2309.13457
- Wang, Q., Ihme, M., Gazen, C., Chen, Y.-F., & Anderson, J. (2024). FireBench: A high-fidelity ensemble simulation framework for exploring wildfire behavior and data-driven modeling. arXiv:2406.08589; *Int. J. Wildland Fire*. https://doi.org/10.1071/WF24097
- Barea, G., Monteiro, C., & Jofre, L. (2025). High-pressure transcritical channel-flow DNS (BLASTNet dataset). https://doi.org/10.1063/5.0296855
- BLASTNet website (accessed 2026-11-25): https://blastnet.github.io/datasets, https://blastnet.github.io/pub, https://blastnet.github.io/tutorial, and the per-dataset pages linked in §2.1.
- BLASTNet v3.0 Zenodo record: https://doi.org/10.5281/zenodo.21348075
- Code: https://github.com/blastnet/kaggle_tutorials, https://github.com/blastnet/blastnet2_sr_benchmark

# PhotonDecay

PhotonDecay is a local lifetime-imaging bench for labelled synthetic fluorescent films. It reads true 16-bit photon-count images with independent detector support, reconstructs single-decay lifetime and material response at each native detector site, and compares physically recorded trigger periods and independent returns.

## Run

```sh
docker compose up --build --wait
```

Open [PhotonDecay](http://127.0.0.1:20648/) and click **Open synthetic photon visits**. The named volume `photondecay-248_detector-revision` retains original counts and saved observations through container replacement. Set `PHOTONDECAY_HOST_PORT` to choose another loopback port. The application runs with Python 3.11 and the pinned dependencies in `requirements.lock`. Put matching local Linux wheels in `.wheelhouse/` for installation without a network in an already available base image.

## Measure a decay

1. Select **Split lifetime films** and **Read the original exposure gate card**. Check the physical shutter window and reset count encoded in that original. The separate original download preserves the 16-bit count image and mask.
2. **Audit original photon gates** reports per-site coverage. In **Covered lifetime return**, the native site (62, 34) has 20 read gates and four genuinely unobserved gates. **Read the native photon decay trace** retains the individual original filenames and values.
3. On **Original dark field**, **Measure the separate dark-field background rate** estimates counts per nanosecond. On **Split lifetime films**, **Map the native single-decay lifetime** fits the actual gate integrals after the pulse across the detector. **Calibrate an impulse response** uses the film and the independent **Original impulse response**, then verifies at a separate known film site. **Two component witness** exercises a nonnegative comparison of two independently specified lifetime standards.
4. **Correct first-photon pile-up** uses the original tagged reset count and observed earlier photons to calculate the surviving population for each later gate. **Compare independently recorded excitation periods** uses the short and long trigger visits for a material delay witness. **Check a lifetime in an independent visit** compares native fits from separate scans.
5. Click **Save finding** and reopen it under **Saved findings**. **Reproduce from captures** reruns the normal measurement. The saved result can be downloaded as a report, numeric grid, or native-image trace plate. **Exchange** can import original counts or restore a verified bundled finding with its original images.


## Check the detector before measuring films

Use **Original detector irradiance ladder** to test the readout against independent illumination levels, or pair it with **Independent detector transfer** to check the same true levels after another visit. The gain report holds out several physical irradiations. The native count range distinguishes ADC saturation, independent acquisition gaps, and display scale. The dark count structure map separates persistent noisy sites from a single noisy gate. Spatial calibration diagnostics operate on original mono count data, not the preview; their linear display fraction is native DN divided by 4,096.

**Audit independent absolute trigger receipts** reads a separate native footer on acquisitions that contain it. The footer records its own clock serial, absolute capture tick, absolute trigger tick, event serial, independent physical emitter state, and photodiode reading. A receipt can identify the trigger the instrument actually logged without assigning measured late emission to a parent. The receipt uses two 61,517-DN stops below the signal body with evenly spaced base-16 marks encoded as 40,000 + digit × 811. Its field widths in digits are 3, 6, 6, 3, 1 and 4, followed by two parity digits. The ordinary tool verifies original receipt identity and elapsed triggers separately from the physical gate card.

## Native data and numerical boundaries

Native photon measurement accepts single-plane unsigned 16-bit grayscale PNG or TIFF plus an optional matching one-bit or grayscale mask. The ordinary media preview uses a logarithmic count display. Original count calculations and the original download retain the exact 16-bit values. A saturated body pixel and a truly masked pixel both lack numeric support. Single originals are subject to the 18 MiB and 750,000-pixel bounds. A batch can retain 384 original exposures. The ordinary intake ZIP accepts at most 42 exposures per upload and 40 MiB compressed, 56 MiB expanded, 14 MiB per member and five million pixels decoded. A recorded visit can have 3–96 gates. Numerical lifetime fits require four supported retained gates. One measurement has a 12-million-source-pixel working budget, and one spatial lifetime region at most 10,000 detector sites.

The native acquisition card uses two 61,940-DN stops near the top, with evenly spaced cells of 3,072 DN or 56,112 DN. The bit fields, in order, are visit ID (5 bits), actual acquisition ordinal (7), gate open (7), gate close (7), physical period (7), reset count (16), and role (3). Values are little-endian within each field. The two parity cells are the even and odd payload bit sums modulo two. Time ticks are 0.25 ns. Four isolated native detector fiducials use count levels 53,600, 49,688, 45,700 and 42,617 DN in top-left, top-right, bottom-left and bottom-right order. The upper-left column plus four starts the body, the upper-right column minus three is the exclusive end, the upper-left row plus four starts the body, and the bottom-left row minus one is its exclusive end. The original fitting roles are sample, dark, impulse, mixture, independent, first photon, cadence and support exercise.

The normal decay estimates the integral of an exponential over each physically observed gate. The ordinary impulse correction assumes shared response on the selected native grid, uses complete equally spaced gates, and forwards the measured normalized impulse through the candidate decays. Component and phasor views require their recorded support and do not by themselves prove chemical identity. First-photon correction assumes a known common reset total, complete gates from time zero and independent reset windows. The teaching files simulate optical counting on inert films. Recorded fixtures and genuine masks are reproducible inputs for evaluating the image algorithms. [Time-domain gated phase convention](https://pmc.ncbi.nlm.nih.gov/articles/PMC8840623/) · [First-photon counting model](https://doi.org/10.1364/OL.511914)

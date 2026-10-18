# Sample data: run the whole pipeline in the demo

`kuration-drive-sample.zip` (11.5 MB) holds **15 real one-minute driving recordings** from comma2k19 Chunk 1: 5 daytime highway routes × 3 segments each, picked for curves and lane changes. Each recording has:
- camera video,
- steering and speed,
- gyro (motion sensor) readings.

The logs are comma's original files. The video is shrunk to 320×240; the pipeline uses 160×120 frames anyway, and every video keeps its exact original frame count. Rebuild it any time with `docker compose run --rm dev make sample-data`.

Data: [comma2k19](https://github.com/commaai/comma2k19) by comma.ai, MIT licence.

## Demo script (about 10 minutes on a laptop)

Start the platform with `docker compose up -d`, open http://localhost:8000 and sign up. The numbers in brackets below are what a run of this exact file produced.

**1. Sources: upload it.**
1. Keep **Kind = Upload a file**.
2. Choose `samples/kuration-drive-sample.zip`.
3. Leave **Run the fault bench** ticked.
4. Click **Upload and ingest**.

The card counts up through 22 jobs and turns **Ready** (about 4 minutes). The work runs as:
- one ingest job per recording (each decodes its video);
- one calibration job (fits the camera to the gyro);
- four scoring jobs in parallel;
- one health job.

Open **Cluster** while it runs to watch the worker containers come and go.

**2. Health: show the check working.**
- Tiles: **13 consistent, 2 inconsistent** (both *weak coupling*).
- **Fault bench:**
  - every planted fault caught (**60 of 60**);
  - causes named: *clock desync* for all 36 time shifts, *stuck sensor* for all 12 frozen ones, *reversed sensor* for 8 of the 12 flips.
- Click any recording to see the orange line (what the steering says) against the blue one (what the gyro measured) and the green one (what the camera saw), plus the video scrubber.
- Switch **View as** to `shift_1.0s`: the orange line trails, and the strip turns red.

**3. Recipes: show the preview.**
1. Pick the **curated** recipe.
2. Set **Preview on** to this source.

On the preview:
- windows from inconsistent recordings drop **8.4% → 0%**;
- curves go **10% → 17%**;
- lane changes go **9% → 20%**.

Toggle **Mix** between *natural* and *stratified* to see the difference live.

**4. Datasets: build it.** Click **Build dataset**. It's ready in about 2 minutes with **246 windows**. Download `manifest.parquet` (which clips) and `datasheet.json` (how the dataset was made). Then click **Export training bundle**.

**5. Train (optional, laptop CPU, about 2 minutes).**
```bash
mkdir -p bundles && tar xf storage/users/<your-id>/bundles/dataset<N>.tar -C bundles
docker compose run --rm dev make train-bundle BUNDLE=dataset<N> STEPS=150 BATCH=32
```
This is a short demo run (about 3° error), not a real result. The real training is 3,000 steps per run on the A6000; see [docs/RESULTS.md](../docs/RESULTS.md).

**6. Models: upload it.**
1. Upload `dataset<N>-model.tgz` and pick the dataset it was trained on.
2. With a Hugging Face write token saved, **Publish** sends it to the Hub.

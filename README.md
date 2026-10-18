# kuration-drive

**Picking the driving data a self-driving model can actually learn from.**

## The problem

Self-driving models, and the "world models" that simulate driving, learn from recordings of real driving. Each recording has the camera video plus what the driver did: steering and speed. From thousands of these, a model learns cause and effect: *"when the driver steers left, the road ahead swings like this."*

Real recordings have two problems:

- **Sometimes the recording is wrong.** A sensor's clock drifts, so the steering is logged half a second late. A sensor is wired backwards, or freezes. The video shows a left turn while the log says the driver went straight. A model trained on that learns the wrong lesson.
- **Most driving is uneventful.** On a highway, almost every minute is straight road. Curves, lane changes and hard braking are only a small share of the data, and those are exactly the moments where models fail.

## The core idea

1. **Check every recording against what really happened.** From the steering and speed, we can work out how fast the car *should* be turning. The camera, and the car's motion sensor, show how fast it *actually* turned. If the two agree, the recording is trustworthy. If they don't, we leave it out and say why: logged late, wired backwards, or frozen.
2. **Give the rare moments a fair share.** From the trustworthy recordings, we pick a balanced set: as much gentle turning, sharp turning, lane changing and braking as straight road.
3. **Show that it matters.** We trained the same steering model twice on the same amount of data: once on randomly picked clips, once on our selection. On curves, the model trained on our selection made **19% smaller steering errors**; overall it was about the same.

On 188 real recordings, the check caught 86–97% of deliberately planted sensor faults, depending on the kind. It wrongly flagged 1 clean recording out of 39.

All of this comes with a simple web app: sign up, add recordings, see which ones are healthy, design a dataset, and build it.

## How we used the Kuration SDK

[Kuration](https://arxiv.org/abs/2610.09305) is AIntropy's toolkit for choosing training data. It already knows how to read recordings, cut them into short clips, measure each clip, pick a subset, and write training-ready files, all repeatably. But it was built for video games, where the "actions" are key presses. It didn't understand a steering wheel.

We didn't change Kuration. We **plugged in** the driving-specific pieces, registered with one line, and Kuration runs them as if they were its own:

| What we added | What it does, in plain words | Its name in Kuration |
|---|---|---|
| A car-data reader | Opens a driving recording and lines up the video, steering, speed and motion sensor in time | `drive/comma2k19` (adapter) |
| A match checker | For every 2-second clip: does the steering agree with how the car actually turned, and is it late? | `drive/ego-motion` (transform) |
| A keep-or-drop rule | Leaves out whole recordings whose steering doesn't match reality | `drive/segment-verdict` (filter) |
| A fair-share picker | Takes an equal number of clips from straight road, gentle turns, sharp turns, lane changes and braking | `drive/stratified` (selection method) |
| A random picker | Picks clips at random, as the "no curation" comparison | `drive/uniform` (selection method) |

Everything else is Kuration's own machinery: cutting recordings into clips, measuring, selecting, writing the training files, and keeping a record of exactly how each dataset was made. A curated dataset is one short Kuration pipeline:

```
driving recordings
  → cut into 2-second clips                       (Kuration)
  → check each clip against what really happened   (our match checker)
  → leave out recordings that don't match         (our keep-or-drop rule)
  → pick a fair share of rare moments              (our fair-share picker)
  → write training-ready files                    (Kuration)
```

Building this also showed where Kuration falls short for real-world data. For example, its built-in balancing can't give rare moments more than their natural share, which is why we wrote our own picker. These findings are written up for the Kuration team in [docs/GAPS.md](docs/GAPS.md).

---

More detail: [results](docs/RESULTS.md) · [using the platform, with screenshots](docs/PLATFORM_GUIDE.md) · [technical SDK details](docs/SDK_USAGE.md) · [running it](docs/RUNNING.md) · [full write-up](docs/README.md)

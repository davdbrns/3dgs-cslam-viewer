# 3DGS C-SLAM viewer

A [viser](https://viser.studio) viewer for multi-agent 3D Gaussian Splatting C-SLAM maps. It shows several maps at once with per-layer toggles, agent trajectories and loop closures. You can follow an agent's path, snap the camera to the nearest agent view, and level the view to gravity.

## Run

Requires Python 3.10–3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run cslam-viewer [run folders | folders of runs | .ply files ...]
```

Or use the launcher, which picks runs from `runs/`, finds a free port and opens the browser (Linux: uses `ss`, `curl`, `xdg-open`, and `fzf` if installed):

```bash
./view.sh                    # pick runs with fzf (Tab marks several)
./view.sh all                # every run in runs/
./view.sh euroc replica      # runs whose name contains these words
./view.sh office --max-splats 1000000   # options after the runs go to cslam-viewer
```

Open http://127.0.0.1:8080. To load more data, drop files or whole run folders anywhere on the window, or paste a path into **Load > Path**.

Options: `--port 8080`, `--upload-port` (default port + 1, receives dropped files), `--max-splats 3000000`, `--min-opacity 0.05`, `--max-points 4000000` (per point-cloud map), `--host 127.0.0.1`.

## Input

Put run folders in `runs/` (ignored by git) or pass them on the command line. A run folder looks like this:

```
<run>/
  manifest.json      # lists maps, optional map labels and debug data; optional
  trajectories.npz   # agent_ids, agent{i}_kf_ids, agent{i}_optimized_kf_c2w (K,4,4), same world frame as the maps
                     # optional ground truth: agent{i}_gt_kf_c2w (K,4,4), agent{i}_gt_c2w (all frames, for drawing)
  loops.npz          # src_pos, tgt_pos, accepted, intra, ... ; optional
  maps/*.ply         # standard 3DGS PLY, or a plain point cloud (x, y, z, optional red/green/blue); binary little endian
```

A loose `.ply` becomes its own layer. If there is no manifest, `*_yup.ply` copies are skipped, because they are in a different frame than the poses.

A PLY without the 3DGS fields is drawn as a point cloud (*Point size* under **View**). Above *Max points / map* a fixed random subset is shown.

### Debug runs

A manifest can name its maps, give scalar maps a color legend, and carry per-frame evaluation data for agent 0 (one entry per keyframe):

```json
{
  "maps": ["maps/gs.ply", "maps/depth.ply", "maps/views.ply", "maps/gs_size.ply"],
  "map_labels": {"maps/gs.ply": "3DGS", "maps/depth.ply": "Depth points", "maps/views.ply": "Views per point",
                 "maps/gs_size.ply": "Gaussian size"},
  "map_legends": {
    "maps/gs_size.ply": {"title": "Gaussian size: largest axis, 1 sigma", "colorbar": "maps/legends/gs_size.png",
                         "ticks": [[0, "<=5 mm"], [0.5, "5 cm"], [1, ">=50 cm"]],
                         "special": [[[90, 90, 90], "label of a color outside the bar"]], "note": "markdown"}
  },
  "debug": {
    "frames": "debug/frames.npz",
    "images": {"render": "debug/render", "gt": "debug/gt", "error": "debug/error", "depth_error": "debug/depth_error"},
    "image_legends": {"error": {"title": "...", "colorbar": "debug/legends/error.png", "ticks": [[0, "0"], [1, ">= 0.4"]]},
                      "depth_error": {"...": "same fields"}}
  }
}
```

A color bar is a 1-pixel-high PNG, left end = tick position 0. Older manifests with `error_max` / `error_colorbar` still work.

`frames.npz` holds `time_s`, `is_test`, `psnr`, `ssim`, `lpips` and optionally `turn_rate_dps`, `speed_mps`, `sharpness`, `pose_err_px`, `brightness`, `person`, `vehicle`, `bike`, `no_depth`, `sky` (shares 0-1), `depth_err_med` (m), `floater_frac`, `depth_valid` (shares 0-1). Images are `NNNN.jpg` by keyframe index. Such runs get two extra tiles (movable, dockable panels):

- **Plots**: PSNR per image (train line, test dots) stacked over turn rate, speed, sharpness, brightness, moving objects, sky, depth error and floaters, with a red needle at the current frame through all rows. Rows without data are left out.
- **Images**: render | ground truth, color error | depth error (rendered vs. sensor depth), and both color scales, for the current frame, with the frame's metrics.

Only the first map of a multi-map run loads at start; the others load the first time they are shown. The legends (and notes) of the visible scalar maps appear under *Show map*.

The tiles follow the *Keyframe* slider and playback. ~/mapping/debug/export_viewer_run.py on the cluster writes these folders.

## Controls

| Action | Input |
| --- | --- |
| Orbit / pan / zoom | left drag / right drag / scroll |
| Fly | WASD, Q/E, arrow keys |
| Set orbit center | Ctrl+click on the map |
| Frame everything | View > Frame all |
| Gravity down | View > Gravity down (auto: mean camera up of all agents, snapped to the nearest world axis; override with *Up axis*) |
| Follow an agent | Follow agent > pick agent, move the *Keyframe* slider or press *Play* |
| Camera mode | Follow agent > *Camera*: Free, Agent (its view), Chase (above and behind, looking down at it), Top-down |
| Switch maps | Layers > run > *Show map* dropdown (the checkboxes below allow any mix) |
| Best-quality view | Follow agent > Snap to nearest agent view (closest keyframe pose to the current camera) |

In every camera mode except *Agent*, a frustum marks the agent's pose. *Chase distance* and *Top-down height* start from the scene size. *Level horizon* (agent view) replaces the agent's roll with gravity up; chase and top-down always follow the agent's heading on the ground plane.

Each run in **Layers** has toggles for its maps, trajectories, keyframe frustums, accepted loops (magenta inter-agent, yellow intra-agent) and rejected loops (grey).

Runs with ground truth also get:

- **Ground truth**: the GT paths, in a lighter shade of each agent's color.
- **GT error lines**: dark lines from each estimated keyframe to its GT pose.
- **Align GT to estimate**: one rigid (Umeyama, no scale) fit over all agents together. Off means GT is drawn in its stored frame, which for MAGiC-SLAM runs is already the map frame, since each agent starts at its first GT pose.
- **ATE RMSE** per agent, raw or aligned to match the toggle. The joint fit minimizes the error over all agents, so a single agent's aligned ATE can be higher than its raw one.

## Notes

- Large maps are pruned on load. Splats below *Min opacity* are dropped, then at most *Max splats / map* are kept, ranked by opacity × projected area. The layer hint shows how many are shown. Change the settings and press *Reload maps*.
- Only the base color (SH degree 0) is rendered; viser's splat renderer has no view-dependent color.
- Browsers do not reveal local file paths, so dropped files are uploaded to a temp folder that is removed on exit. For very large local runs, the command line or the *Path* field avoids that copy.
- Drag and drop uses viser's internal `RunJavascriptMessage`, which is why `viser` is pinned.
- If the viewer runs on a remote machine, forward both the viewer port and the upload port.

## License

MIT, see [LICENSE](LICENSE).
